"""
EIA Electricity Generation Data Fetcher & Analyzer
====================================================
Fetches official EIA data on US electricity generation by state, source, and year.
Designed for use in Claude Code for MOFmaker energy market research.

Data Sources (all from EIA Historical State Data page):
  - annual_generation_state.xls: Net generation by state, source, producer type (1990-2024)
  - existcapacity_annual.xlsx: Installed capacity by state, source, producer type (1990-2024)
  - emission_annual.xlsx: CO2, SO2, NOx emissions by state (1990-2024)

Usage:
  python fetch_eia_data.py              # Fetch all data, save as CSV/parquet
  python fetch_eia_data.py --no-fetch   # Skip download, use cached files
  python fetch_eia_data.py --query      # Interactive query mode

After fetching, use query functions or load the CSV files directly.
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path

# =============================================================================
# Configuration
# =============================================================================

DATA_DIR = Path(__file__).parent / "eia_raw"  # Stores downloaded EIA files and processed CSVs
DATA_DIR.mkdir(exist_ok=True)

EIA_URLS = {
    "generation_annual": "https://www.eia.gov/electricity/data/state/annual_generation_state.xls",
    "generation_monthly": "https://www.eia.gov/electricity/data/state/generation_monthly.xlsx",
    "capacity_annual": "https://www.eia.gov/electricity/data/state/existcapacity_annual.xlsx",
    "emissions_annual": "https://www.eia.gov/electricity/data/state/emission_annual.xlsx",
}

# Standardize EIA's inconsistent source naming
SOURCE_MAPPING = {
    "Coal": "Coal",
    "Petroleum": "Petroleum",
    "Petroleum Liquids": "Petroleum",
    "Petroleum Coke": "Petroleum",
    "Natural Gas": "Natural Gas",
    "Other Gases": "Natural Gas",  # blast furnace gas, etc.
    "Nuclear": "Nuclear",
    "Hydroelectric Conventional": "Hydro",
    "Conventional Hydroelectric": "Hydro",
    "Wind": "Wind",
    "Solar Thermal and Photovoltaic": "Solar",
    "Solar": "Solar",
    "Solar Photovoltaic": "Solar",
    "Solar Thermal": "Solar",
    "Wood and Wood Derived Fuels": "Biomass",
    "Biomass": "Biomass",
    "Other Biomass": "Biomass",
    "Geothermal": "Geothermal",
    "Other": "Other",
    "Other Energy Sources": "Other",
    "Pumped Storage": "Pumped Storage",
    "Hydroelectric Pumped Storage": "Pumped Storage",
}

# For higher-level grouping
SOURCE_CATEGORY = {
    "Coal": "Fossil",
    "Natural Gas": "Fossil",
    "Petroleum": "Fossil",
    "Nuclear": "Nuclear",
    "Hydro": "Renewable",
    "Wind": "Renewable",
    "Solar": "Renewable",
    "Biomass": "Renewable",
    "Geothermal": "Renewable",
    "Pumped Storage": "Storage",
    "Other": "Other",
}

# =============================================================================
# CRITICAL: Generation vs. Storage Classification
# =============================================================================
# Battery energy storage systems (BESS) and pumped hydro storage are NOT
# generation sources. They store and time-shift energy produced by other sources.
# When calculating total generation capacity, supply adequacy, or net new
# generation, storage must NEVER be summed with generation sources.
#
# Example: 10 GW solar + 10 GW BESS = 10 GW of generation (with better
# utilization), NOT 20 GW of generation.
#
# Use these constants to filter correctly:
GENERATION_SOURCES = {"Coal", "Natural Gas", "Petroleum", "Nuclear",
                       "Hydro", "Wind", "Solar", "Biomass", "Geothermal", "Other"}
STORAGE_SOURCES = {"Pumped Storage"}  # Add "Battery Storage" if EIA data includes it
NON_GENERATION_CATEGORIES = {"Storage"}  # Do NOT sum with generation for supply adequacy


# =============================================================================
# Data Fetching
# =============================================================================

def fetch_all_data():
    """Download all EIA data files. Requires internet access."""
    import urllib.request

    for name, url in EIA_URLS.items():
        ext = url.split(".")[-1]
        filepath = DATA_DIR / f"{name}.{ext}"
        print(f"Downloading {name}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"  Saved to {filepath}")
        except Exception as e:
            print(f"  ERROR downloading {name}: {e}")
            print(f"  You can manually download from: {url}")

    print("\nDone downloading. Now processing...")
    process_generation_data()
    process_capacity_data()
    print("\nAll data processed. CSV files ready in:", DATA_DIR)


def process_generation_data():
    """Process the annual generation XLS into a clean CSV."""
    xls_path = DATA_DIR / "generation_annual.xls"
    if not xls_path.exists():
        print("  generation_annual.xls not found, skipping")
        return

    print("Processing generation data...")

    # The EIA file has a header row, then data
    # Columns: YEAR, STATE, TYPE OF PRODUCER, ENERGY SOURCE, GENERATION (Megawatthours)
    # EIA file has a title row before the actual headers; try header=1 first
    df = pd.read_excel(xls_path, header=0)
    # Check if first column name contains 'YEAR' — if not, the real headers are row 1
    first_col = str(df.columns[0]).strip().upper()
    if "YEAR" not in first_col:
        df = pd.read_excel(xls_path, header=1)

    # Normalize column names
    df.columns = [c.strip().upper() for c in df.columns]

    # Rename to clean names
    col_map = {}
    for c in df.columns:
        if "YEAR" in c:
            col_map[c] = "year"
        elif "STATE" in c:
            col_map[c] = "state"
        elif "PRODUCER" in c:
            col_map[c] = "producer_type"
        elif "SOURCE" in c or "ENERGY" in c:
            col_map[c] = "energy_source"
        elif "GENERATION" in c:
            col_map[c] = "generation_mwh"
    df = df.rename(columns=col_map)

    # Clean data
    df = df.dropna(subset=["year", "state"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["generation_mwh"] = pd.to_numeric(df["generation_mwh"], errors="coerce")
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    # Add standardized source column
    if "energy_source" in df.columns:
        df["source"] = df["energy_source"].map(SOURCE_MAPPING).fillna(df["energy_source"])
        df["source_category"] = df["source"].map(SOURCE_CATEGORY).fillna("Other")

    # Convert MWh to TWh for easier reading
    df["generation_twh"] = df["generation_mwh"] / 1_000_000

    # Save
    csv_path = DATA_DIR / "generation_by_state_source_year.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved {len(df)} rows to {csv_path}")

    # Also create a summary: total generation by source and year (US-level)
    us_total = df[df["state"] == "US-Total"].copy() if "US-Total" in df["state"].values else \
               df[df["state"].str.contains("US", case=False, na=False)].copy()

    if len(us_total) == 0:
        # Aggregate from state data
        us_total = df[df["state"] != "US-Total"].groupby(
            ["year", "source", "source_category"]
        ).agg({"generation_mwh": "sum", "generation_twh": "sum"}).reset_index()

    summary_path = DATA_DIR / "us_generation_by_source_year.csv"
    us_summary = us_total.groupby(["year", "source"]).agg(
        {"generation_twh": "sum"}
    ).reset_index()
    us_summary.to_csv(summary_path, index=False)
    print(f"  Saved US summary to {summary_path}")

    return df


def process_capacity_data():
    """Process the annual capacity XLSX into a clean CSV."""
    xlsx_path = DATA_DIR / "capacity_annual.xlsx"
    if not xlsx_path.exists():
        print("  capacity_annual.xlsx not found, skipping")
        return

    print("Processing capacity data...")

    df = pd.read_excel(xlsx_path, header=0)
    first_col = str(df.columns[0]).strip().upper()
    if "YEAR" not in first_col and "PERIOD" not in first_col:
        df = pd.read_excel(xlsx_path, header=1)
    df.columns = [c.strip().upper() for c in df.columns]

    # Rename columns
    col_map = {}
    for c in df.columns:
        if "YEAR" in c or "PERIOD" in c:
            col_map[c] = "year"
        elif "STATE" in c:
            col_map[c] = "state"
        elif "PRODUCER" in c:
            col_map[c] = "producer_type"
        elif "SOURCE" in c or "ENERGY" in c or "TECHNOLOGY" in c:
            col_map[c] = "energy_source"
        elif "NAMEPLATE" in c:
            col_map[c] = "nameplate_capacity_mw"
        elif "SUMMER" in c:
            col_map[c] = "summer_capacity_mw"
    df = df.rename(columns=col_map)

    df = df.dropna(subset=["year", "state"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    if "energy_source" in df.columns:
        df["source"] = df["energy_source"].map(SOURCE_MAPPING).fillna(df["energy_source"])
        df["source_category"] = df["source"].map(SOURCE_CATEGORY).fillna("Other")

    csv_path = DATA_DIR / "capacity_by_state_source_year.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved {len(df)} rows to {csv_path}")

    return df


# =============================================================================
# Query Functions — use these in Claude Code or interactive Python
# =============================================================================

def load_generation():
    """Load the processed generation CSV. Returns a DataFrame."""
    path = DATA_DIR / "generation_by_state_source_year.csv"
    if not path.exists():
        print(f"Data file not found at {path}")
        print("Run: python fetch_eia_data.py  (to download and process)")
        return None
    return pd.read_csv(path)


def load_capacity():
    """Load the processed capacity CSV. Returns a DataFrame."""
    path = DATA_DIR / "capacity_by_state_source_year.csv"
    if not path.exists():
        print(f"Data file not found at {path}")
        print("Run: python fetch_eia_data.py  (to download and process)")
        return None
    return pd.read_csv(path)


def generation_by_state(state: str, year: int = None, producer_type: str = "Total Electric Power Industry"):
    """
    Get generation data for a specific state.
    
    Args:
        state: Two-letter state code (e.g., 'TX', 'VA', 'CA')
        year: Specific year, or None for all years
        producer_type: Filter by producer type (default: total)
    
    Returns:
        DataFrame with generation by source
    """
    df = load_generation()
    if df is None:
        return None

    mask = df["state"].str.upper() == state.upper()
    if "producer_type" in df.columns and producer_type:
        mask &= df["producer_type"].str.contains(producer_type, case=False, na=False)
    if year:
        mask &= df["year"] == year

    result = df[mask].copy()
    if year:
        result = result.sort_values("generation_twh", ascending=False)
    else:
        result = result.sort_values(["year", "generation_twh"], ascending=[True, False])
    return result


def generation_by_source(source: str, year: int = None, top_n: int = 10):
    """
    Get generation for a specific energy source across states.
    
    Args:
        source: Energy source (e.g., 'Solar', 'Wind', 'Nuclear', 'Natural Gas', 'Coal')
        year: Specific year, or None for most recent
        top_n: Number of top states to return
    
    Returns:
        DataFrame with top states for this source
    """
    df = load_generation()
    if df is None:
        return None

    if year is None:
        year = df["year"].max()

    mask = (df["source"].str.lower() == source.lower()) & (df["year"] == year)
    if "producer_type" in df.columns:
        mask &= df["producer_type"].str.contains("Total", case=False, na=False)

    result = df[mask].sort_values("generation_twh", ascending=False)

    # Exclude US total rows
    result = result[~result["state"].str.contains("US|Total", case=False, na=False)]

    return result.head(top_n)


def national_mix(year: int = None):
    """
    Get the national generation mix for a given year.
    
    Args:
        year: Year to query, or None for most recent
    
    Returns:
        DataFrame with generation by source, sorted by TWh
    """
    df = load_generation()
    if df is None:
        return None

    if year is None:
        year = df["year"].max()

    # Try to use US-Total rows first
    mask = (df["year"] == year)
    if "producer_type" in df.columns:
        mask &= df["producer_type"].str.contains("Total", case=False, na=False)

    us_rows = df[mask & df["state"].str.contains("US|Total", case=False, na=False)]

    if len(us_rows) > 0:
        result = us_rows.groupby("source").agg(
            generation_twh=("generation_twh", "sum")
        ).reset_index()
    else:
        # Aggregate from states
        result = df[mask & ~df["state"].str.contains("US|Total", case=False, na=False)].groupby(
            "source"
        ).agg(generation_twh=("generation_twh", "sum")).reset_index()

    result["share_pct"] = (result["generation_twh"] / result["generation_twh"].sum() * 100).round(1)
    result = result.sort_values("generation_twh", ascending=False)
    return result


def source_trend(source: str, start_year: int = 2010, end_year: int = None):
    """
    Show the trend for a specific source over time (national level).
    
    Args:
        source: Energy source name
        start_year: Start year
        end_year: End year (defaults to most recent)
    
    Returns:
        DataFrame with yearly generation for this source
    """
    df = load_generation()
    if df is None:
        return None

    if end_year is None:
        end_year = df["year"].max()

    mask = (
        (df["source"].str.lower() == source.lower()) &
        (df["year"] >= start_year) &
        (df["year"] <= end_year)
    )
    if "producer_type" in df.columns:
        mask &= df["producer_type"].str.contains("Total", case=False, na=False)

    # Try US total
    us = df[mask & df["state"].str.contains("US|Total", case=False, na=False)]
    if len(us) > 0:
        result = us.groupby("year").agg(generation_twh=("generation_twh", "sum")).reset_index()
    else:
        result = df[mask].groupby("year").agg(generation_twh=("generation_twh", "sum")).reset_index()

    result = result.sort_values("year")
    return result


def state_comparison(states: list, year: int = None):
    """
    Compare generation mix across multiple states.
    
    Args:
        states: List of state codes (e.g., ['TX', 'CA', 'VA'])
        year: Year to compare (default: most recent)
    
    Returns:
        Pivot table with states as columns, sources as rows
    """
    df = load_generation()
    if df is None:
        return None

    if year is None:
        year = df["year"].max()

    mask = (
        df["state"].str.upper().isin([s.upper() for s in states]) &
        (df["year"] == year)
    )
    if "producer_type" in df.columns:
        mask &= df["producer_type"].str.contains("Total", case=False, na=False)

    result = df[mask].groupby(["state", "source"]).agg(
        generation_twh=("generation_twh", "sum")
    ).reset_index()

    pivot = result.pivot_table(
        index="source", columns="state", values="generation_twh", fill_value=0
    )
    pivot = pivot.sort_values(pivot.columns[0], ascending=False)
    return pivot


# =============================================================================
# Interactive Mode
# =============================================================================

def interactive_query():
    """Run interactive query mode."""
    print("\n" + "=" * 60)
    print("EIA Electricity Data — Interactive Query Mode")
    print("=" * 60)

    df = load_generation()
    if df is None:
        return

    years = sorted(df["year"].unique())
    sources = sorted(df["source"].dropna().unique())
    states = sorted(df["state"].dropna().unique())

    print(f"\nData covers: {years[0]}-{years[-1]}")
    print(f"States: {len([s for s in states if len(str(s)) == 2])} + US totals")
    print(f"Sources: {', '.join(sources)}")

    print("\nAvailable queries:")
    print("  1. National generation mix for a year")
    print("  2. State generation breakdown")
    print("  3. Top states for a source")
    print("  4. Source trend over time")
    print("  5. Compare states")
    print("  q. Quit")

    while True:
        choice = input("\nQuery [1-5, q]: ").strip()
        if choice == "q":
            break
        elif choice == "1":
            year = input(f"Year [{years[-1]}]: ").strip()
            year = int(year) if year else years[-1]
            print(national_mix(year).to_string(index=False))
        elif choice == "2":
            state = input("State code (e.g., TX): ").strip()
            year = input(f"Year [{years[-1]}]: ").strip()
            year = int(year) if year else years[-1]
            result = generation_by_state(state, year)
            if result is not None and len(result) > 0:
                print(result[["source", "generation_twh"]].to_string(index=False))
        elif choice == "3":
            source = input(f"Source ({', '.join(sources)}): ").strip()
            year = input(f"Year [{years[-1]}]: ").strip()
            year = int(year) if year else years[-1]
            print(generation_by_source(source, year).to_string(index=False))
        elif choice == "4":
            source = input(f"Source: ").strip()
            print(source_trend(source).to_string(index=False))
        elif choice == "5":
            states_input = input("States (comma-separated, e.g., TX,CA,VA): ").strip()
            state_list = [s.strip() for s in states_input.split(",")]
            year = input(f"Year [{years[-1]}]: ").strip()
            year = int(year) if year else years[-1]
            print(state_comparison(state_list, year).to_string())


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EIA Electricity Generation Data Tool")
    parser.add_argument("--no-fetch", action="store_true", help="Skip downloading, use cached data")
    parser.add_argument("--query", action="store_true", help="Interactive query mode")
    args = parser.parse_args()

    if args.query:
        interactive_query()
    elif not args.no_fetch:
        fetch_all_data()
    else:
        print("Using cached data. Available query functions:")
        print("  national_mix(year)")
        print("  generation_by_state(state, year)")
        print("  generation_by_source(source, year, top_n)")
        print("  source_trend(source, start_year, end_year)")
        print("  state_comparison([states], year)")

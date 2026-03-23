"""
Module 5 — Corpus Builder
==========================
Chunks the US Energy Market domain markdowns into section-level documents with
structured metadata. Extracts embedded tables into standalone CSVs. Creates a
metadata index (JSON) that the agentic search system can filter on.

The corpus has three tiers:
  1. Narrative docs (markdown sections with metadata headers)
  2. Table CSVs (structured data extracted from prose)
  3. EIA queryable data (Python functions, not files — handled by agentic tools)

Usage:
  python build_corpus.py
"""

import json
import re
import os
import csv
from pathlib import Path
from io import StringIO

# ── Paths ──────────────────────────────────────────────────────────────────
# When running in Claude container, source files are in /mnt/user-data/uploads
# When running locally, they should be in ./source_docs/ or passed via env var
_default_source = Path("/mnt/user-data/uploads")
if not _default_source.exists():
    _default_source = Path(__file__).parent / "source_docs"

SOURCE_DIR = Path(os.environ.get("SOURCE_DIR", str(_default_source)))
CORPUS_DIR = Path(os.environ.get("CORPUS_DIR", str(Path(__file__).parent / "corpus")))
NARRATIVE_DIR = CORPUS_DIR / "narrative"
TABLES_DIR = CORPUS_DIR / "tables"
METADATA_DIR = CORPUS_DIR / "metadata"

# Domain files to process
DOMAIN_FILES = {
    "Domain_1_US_Energy_Supply.md": {
        "domain": "supply",
        "domain_number": 1,
        "title": "US Energy Supply",
        "date": "2026-02-15",
    },
    "Domain_2_US_Energy_Demand.md": {
        "domain": "demand",
        "domain_number": 2,
        "title": "US Energy Demand",
        "date": "2026-02-15",
    },
    "Domain_3_Data_Center_Energy_Consumption.md": {
        "domain": "data_centers",
        "domain_number": 3,
        "title": "Data Center Energy Consumption",
        "date": "2026-02-15",
    },
    "Domain_4_Trends_and_Disruptions.md": {
        "domain": "trends",
        "domain_number": 4,
        "title": "Trends and Disruptions",
        "date": "2026-02-15",
    },
    "Domain_4_5_The_Imperative_for_MOF_Based_Cooling.md": {
        "domain": "mof_cooling",
        "domain_number": 4.5,
        "title": "The Imperative for MOF-Based Cooling",
        "date": "2026-02-15",
    },
}

# Also include the meta-documents (overlap audit, review proposal)
META_FILES = {
    "Domain_4_overlap_audit.md": {
        "domain": "meta",
        "domain_number": 0,
        "title": "Domain 4 Overlap Audit",
        "date": "2026-02-15",
        "doc_type": "audit",
    },
    "Domain_4_5_review_proposal.md": {
        "domain": "meta",
        "domain_number": 0,
        "title": "Domain 4.5 Review Proposal",
        "date": "2026-02-15",
        "doc_type": "review",
    },
}


def extract_sections(text: str, domain_info: dict) -> list[dict]:
    """
    Split a domain markdown into section-level chunks.
    
    Uses ## headers as section boundaries (not ### — those stay within their
    parent section to preserve context). Each chunk gets metadata.
    """
    sections = []
    
    # Split on ## headers (level 2), keeping the header with its content
    # Pattern: start of line, ##, space, then the title
    parts = re.split(r'\n(?=## )', text)
    
    # The first part is the preamble (title, date, sources)
    preamble = parts[0].strip()
    if preamble:
        sections.append({
            "content": preamble,
            "section": "0_preamble",
            "section_title": "Preamble and Overview",
            "domain": domain_info["domain"],
            "domain_number": domain_info["domain_number"],
            "domain_title": domain_info["title"],
            "date": domain_info["date"],
            "doc_type": domain_info.get("doc_type", "research"),
        })
    
    # Process each ## section
    for part in parts[1:]:
        part = part.strip()
        if not part:
            continue
        
        # Extract section number and title from the ## header
        header_match = re.match(r'## (\d+[\.\d]*\.?\s*)(.*)', part)
        if header_match:
            section_num = header_match.group(1).strip().rstrip('.')
            section_title = header_match.group(2).strip()
        else:
            # Fallback: use the whole first line
            first_line = part.split('\n')[0].replace('## ', '')
            section_num = "0"
            section_title = first_line
        
        # Extract key entities mentioned in this section
        entities = extract_entities(part)
        
        # Extract any DATA NOTEs
        data_notes = re.findall(r'<!-- DATA NOTE.*?-->', part, re.DOTALL)
        
        sections.append({
            "content": part,
            "section": section_num,
            "section_title": section_title,
            "domain": domain_info["domain"],
            "domain_number": domain_info["domain_number"],
            "domain_title": domain_info["title"],
            "date": domain_info["date"],
            "doc_type": domain_info.get("doc_type", "research"),
            "entities": entities,
            "has_data_notes": len(data_notes) > 0,
            "has_tables": bool(re.search(r'\|.*\|.*\|', part)),
            "word_count": len(part.split()),
        })
    
    return sections


def extract_entities(text: str) -> list[str]:
    """Pull out key entities — sources, organizations, metrics, locations."""
    entities = set()
    
    # Energy sources
    for source in ["natural gas", "coal", "nuclear", "solar", "wind", "hydro",
                    "geothermal", "biomass", "battery", "storage", "BESS"]:
        if source.lower() in text.lower():
            entities.add(source.title() if source != "BESS" else "BESS")
    
    # Organizations
    for org in ["EIA", "FERC", "LBNL", "DOE", "NREL", "PJM", "ERCOT", "CAISO",
                "NRC", "IEA", "EPRI", "NuScale", "TerraPower", "Kairos",
                "GE Vernova", "Holtec", "MOFmaker", "ASHRAE", "Lazard"]:
        if org in text:
            entities.add(org)
    
    # Key metrics
    for metric in ["PUE", "WUE", "LCOE", "COP", "TWh", "GW", "MW", "MWh",
                    "capacity factor", "PPA", "IRA", "OBBBA", "SMR", "HALEU"]:
        if metric in text:
            entities.add(metric)
    
    # States (two-letter codes in context)
    state_matches = re.findall(r'\b([A-Z]{2})\b', text)
    us_states = {"TX", "CA", "VA", "NY", "PA", "FL", "IL", "OH", "GA", "NC",
                 "WA", "OR", "AZ", "NV", "NM", "CO", "WY", "OK", "LA", "MT",
                 "IA", "KS", "MN", "WI", "MI", "IN", "MO", "TN", "KY", "SC",
                 "AL", "MS", "AR", "CT", "MA", "NJ", "MD", "DE", "RI", "NH",
                 "VT", "ME", "HI", "AK", "WV", "NE", "SD", "ND", "ID", "UT"}
    for s in state_matches:
        if s in us_states:
            entities.add(s)
    
    return sorted(entities)


def extract_tables_from_section(content: str, section_id: str) -> list[dict]:
    """
    Extract markdown tables from a section and save as CSV-ready data.
    Returns list of {filename, headers, rows, caption} dicts.
    """
    tables = []
    
    # Find markdown tables: lines starting with |
    lines = content.split('\n')
    table_lines = []
    in_table = False
    caption = ""
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('|') and '|' in stripped[1:]:
            if not in_table:
                # Look back for a caption (bold text or heading before table)
                for j in range(max(0, i-3), i):
                    prev = lines[j].strip()
                    if prev.startswith('**') or prev.startswith('###'):
                        caption = prev.strip('*# ')
                        break
            in_table = True
            table_lines.append(stripped)
        else:
            if in_table and table_lines:
                # End of table — process it
                table = parse_markdown_table(table_lines)
                if table:
                    table["caption"] = caption
                    tables.append(table)
                table_lines = []
                in_table = False
                caption = ""
    
    # Handle table at end of content
    if table_lines:
        table = parse_markdown_table(table_lines)
        if table:
            table["caption"] = caption
            tables.append(table)
    
    return tables


def parse_markdown_table(lines: list[str]) -> dict | None:
    """Parse markdown table lines into headers + rows."""
    if len(lines) < 3:  # header + separator + at least one row
        return None
    
    def split_row(line):
        cells = [c.strip() for c in line.strip('|').split('|')]
        return cells
    
    headers = split_row(lines[0])
    
    # Skip separator line (|---|---|...)
    rows = []
    for line in lines[2:]:
        row = split_row(line)
        if len(row) == len(headers):
            rows.append(row)
    
    if not rows:
        return None
    
    return {"headers": headers, "rows": rows}


def save_table_as_csv(table: dict, table_id: str) -> str:
    """Save extracted table as CSV, return filename."""
    filename = f"{table_id}.csv"
    filepath = TABLES_DIR / filename
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(table["headers"])
        writer.writerows(table["rows"])
    
    return filename


def build_corpus():
    """Main corpus builder."""
    NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    all_docs = []
    all_tables_meta = []
    doc_id = 0
    table_id = 0
    
    print("=" * 60)
    print("Building Module 5 Corpus")
    print("=" * 60)
    
    # ── Process domain files ───────────────────────────────────────────
    for filename, info in {**DOMAIN_FILES, **META_FILES}.items():
        filepath = SOURCE_DIR / filename
        if not filepath.exists():
            print(f"  SKIP: {filename} not found")
            continue
        
        print(f"\n  Processing: {filename}")
        text = filepath.read_text(encoding='utf-8')
        sections = extract_sections(text, info)
        
        for section in sections:
            doc_id += 1
            doc_filename = f"doc_{doc_id:03d}_{info['domain']}_s{section['section']}.md"
            
            # Write the narrative chunk
            narrative_path = NARRATIVE_DIR / doc_filename
            with open(narrative_path, 'w') as f:
                f.write(f"---\n")
                f.write(f"doc_id: {doc_id}\n")
                f.write(f"domain: {section['domain']}\n")
                f.write(f"domain_number: {section['domain_number']}\n")
                f.write(f"section: {section['section']}\n")
                f.write(f"section_title: {section['section_title']}\n")
                f.write(f"date: {section['date']}\n")
                f.write(f"doc_type: {section.get('doc_type', 'research')}\n")
                f.write(f"---\n\n")
                f.write(section['content'])
            
            # Extract tables from this section
            tables = extract_tables_from_section(section['content'], 
                                                  f"d{info['domain_number']}_s{section['section']}")
            for i, table in enumerate(tables):
                table_id += 1
                tid = f"table_{table_id:03d}_{info['domain']}_s{section['section']}_{i}"
                csv_filename = save_table_as_csv(table, tid)
                all_tables_meta.append({
                    "table_id": table_id,
                    "filename": csv_filename,
                    "source_doc_id": doc_id,
                    "domain": section['domain'],
                    "section": section['section'],
                    "section_title": section['section_title'],
                    "caption": table.get("caption", ""),
                    "headers": table["headers"],
                    "row_count": len(table["rows"]),
                })
            
            # Build metadata entry
            meta = {
                "doc_id": doc_id,
                "filename": doc_filename,
                "domain": section['domain'],
                "domain_number": section['domain_number'],
                "domain_title": section.get('domain_title', ''),
                "section": section['section'],
                "section_title": section['section_title'],
                "date": section['date'],
                "doc_type": section.get('doc_type', 'research'),
                "entities": section.get('entities', []),
                "has_data_notes": section.get('has_data_notes', False),
                "has_tables": section.get('has_tables', False),
                "word_count": section.get('word_count', 0),
                "tables": [t["filename"] for t in all_tables_meta if t["source_doc_id"] == doc_id],
            }
            all_docs.append(meta)
        
        print(f"    → {len(sections)} sections extracted")
    
    # ── Save metadata index ────────────────────────────────────────────
    index_path = METADATA_DIR / "corpus_index.json"
    with open(index_path, 'w') as f:
        json.dump({
            "total_docs": len(all_docs),
            "total_tables": len(all_tables_meta),
            "documents": all_docs,
            "tables": all_tables_meta,
            "data_tiers": {
                "narrative": "Markdown section-level documents with YAML frontmatter",
                "tables": "CSV files extracted from embedded markdown tables",
                "eia_data": "Queryable EIA database via Python functions (generation, capacity, emissions by state/source/year, 1990-2024)",
            },
        }, f, indent=2)
    
    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"Corpus built:")
    print(f"  Narrative docs: {len(all_docs)}")
    print(f"  Tables (CSV):   {len(all_tables_meta)}")
    print(f"  Metadata index: {index_path}")
    print(f"  + EIA queryable data (via fetch_eia_data.py functions)")
    
    # Word count summary by domain
    by_domain = {}
    for doc in all_docs:
        d = doc['domain']
        by_domain[d] = by_domain.get(d, 0) + doc['word_count']
    print(f"\n  Words by domain:")
    for d, wc in sorted(by_domain.items(), key=lambda x: -x[1]):
        print(f"    {d}: {wc:,}")
    
    return all_docs, all_tables_meta


if __name__ == "__main__":
    build_corpus()

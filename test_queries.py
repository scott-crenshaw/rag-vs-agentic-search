"""
Module 5 — Test Queries
========================
20 queries spanning 5 difficulty levels, designed to stress-test RAG vs agentic search.
Each query has ground truth, difficulty level, and which data tier(s) contain the answer.
"""

TEST_QUERIES = [
    # ── Level 1: Simple Factual (single doc, single number) ────────────
    {
        "id": 1,
        "query": "How much electricity did the US generate in 2024?",
        "ground_truth": "Approximately 4,086 TWh",
        "difficulty": "simple_factual",
        "required_tiers": ["narrative"],
        "source_domain": "supply",
        "source_section": "1",
        "notes": "Appears in Domain 1 Section 1 and Domain 2 Section 1. Both should work.",
    },
    {
        "id": 2,
        "query": "What is the capacity factor of nuclear power in the US?",
        "ground_truth": "Approximately 93%",
        "difficulty": "simple_factual",
        "required_tiers": ["narrative", "tables"],
        "source_domain": "supply",
        "source_section": "1",
        "notes": "In the capacity factor table, Domain 1 Section 1.",
    },
    {
        "id": 3,
        "query": "How much electricity did US data centers consume in 2023?",
        "ground_truth": "176 TWh, representing 4.4% of total national electricity",
        "difficulty": "simple_factual",
        "required_tiers": ["narrative"],
        "source_domain": "data_centers",  # also in demand and mof_cooling
        "source_section": "1",
        "notes": "Appears in multiple domains. Tests whether system retrieves the most authoritative source.",
    },
    {
        "id": 4,
        "query": "What is the median PUE for hyperscale data centers?",
        "ground_truth": "1.22 (range 1.1-1.35)",
        "difficulty": "simple_factual",
        "required_tiers": ["narrative", "tables"],
        "source_domain": "data_centers",
        "source_section": "1",
        "notes": "In the PUE table. Also appears in Domain 4.5.",
    },

    # ── Level 2: Table Lookup (requires finding the right table) ───────
    {
        "id": 5,
        "query": "Which SMR design uses HALEU fuel and has a construction permit from the NRC?",
        "ground_truth": "TerraPower Natrium (sodium-cooled fast reactor, HALEU fuel, CP accepted) and Kairos Power Hermes (fluoride salt-cooled, HALEU TRISO, CP issued Dec 2023)",
        "difficulty": "table_lookup",
        "required_tiers": ["narrative", "tables"],
        "source_domain": "supply",
        "source_section": "4",
        "notes": "Requires the SMR comparison table from Domain 1 Section 4.1.",
    },
    {
        "id": 6,
        "query": "What were PJM capacity auction clearing prices for the 2025/2026, 2026/2027, and 2027/2028 delivery years?",
        "ground_truth": "$269.92/MW-day (2025/26), $269.92/MW-day (2026/27), check domain for 2027/28",
        "difficulty": "table_lookup",
        "required_tiers": ["narrative", "tables"],
        "source_domain": "supply",
        "source_section": "6",
        "notes": "PJM capacity price table in Domain 1 Section 6.4.",
    },
    {
        "id": 7,
        "query": "Compare the power consumption per GPU across NVIDIA architectures from A100 through Rubin.",
        "ground_truth": "A100: 400W, H100: 700W, H200: 700W, B100: 700W, B200: 1000W, GB200 NVL72: 1200W, Rubin: 1000W (per-GPU TDP)",
        "difficulty": "table_lookup",
        "required_tiers": ["narrative", "tables"],
        "source_domain": "trends",
        "source_section": "4",
        "notes": "Per-GPU TDP table in Domain 4 Section 4.1.",
    },

    # ── Level 3: Cross-Domain (requires linking information across docs) ─
    {
        "id": 8,
        "query": "How does the interconnection queue bottleneck affect data center power procurement strategies?",
        "ground_truth": "Queue has ~10,300 projects / ~2,300 GW with only 13% completion rate and 4+ year timelines. This drives data centers toward behind-the-meter generation (56 GW pipeline per Cleanview), direct utility contracts, and efficiency measures that avoid needing new grid connections.",
        "difficulty": "cross_domain",
        "required_tiers": ["narrative"],
        "source_domain": "multiple",  # supply section 3 + trends section 3.1 + demand
        "source_section": "multiple",
        "notes": "Domain 1 Section 3 (queue stats) + Domain 4 Section 3.1 (BTM generation) + Domain 1 MOFmaker implication.",
    },
    {
        "id": 9,
        "query": "What is the relationship between rising GPU power density and data center cooling challenges?",
        "ground_truth": "GPU TDP has risen from 400W (A100) to 1200W (GB200), rack power from 10kW to 120kW. This increases absolute cooling energy even as PUE improves (denominator effect). Drives shift toward liquid cooling for sensible heat, but latent load (dehumidification) remains an air-side problem.",
        "difficulty": "cross_domain",
        "required_tiers": ["narrative"],
        "source_domain": "multiple",  # trends 4.1 + data_centers 1-2 + mof_cooling 1.2
        "source_section": "multiple",
        "notes": "Domain 4 Section 4.1 (GPU power) + Domain 3 Section 2 (cooling) + Domain 4.5 Section 1.2 (latent vs sensible).",
    },
    {
        "id": 10,
        "query": "How do PPA pricing trends connect to the OBBBA policy changes?",
        "ground_truth": "OBBBA accelerated phaseout of wind/solar credits (must be in service by Dec 2027, safe harbor by July 2026) while preserving nuclear/geothermal/storage credits. PPA prices rose ~4% within weeks of OBBBA passage. Wind PPAs rising faster than solar. Nuclear PPAs emerging (Meta/Constellation, Microsoft/TMI).",
        "difficulty": "cross_domain",
        "required_tiers": ["narrative"],
        "source_domain": "multiple",  # trends 1.1 + supply 6.6
        "source_section": "multiple",
        "notes": "Domain 4 Section 1.1 (OBBBA) + Domain 1 Section 6.6 (PPA pricing).",
    },

    # ── Level 4: Quantitative / EIA Data (requires structured data) ────
    {
        "id": 11,
        "query": "What is the top solar-generating state in the US and how much did it produce?",
        "ground_truth": "Answerable from EIA data. Texas and California are the leaders. Exact TWh from the database.",
        "difficulty": "quantitative",
        "required_tiers": ["eia_data"],
        "source_domain": "eia_database",
        "source_section": "n/a",
        "notes": "Requires query_eia: generation_by_source('Solar'). RAG can only approximate from Domain 1 prose.",
    },
    {
        "id": 12,
        "query": "How has coal generation changed in Texas from 2010 to the most recent year?",
        "ground_truth": "Answerable from EIA data. Should show significant decline over the period.",
        "difficulty": "quantitative",
        "required_tiers": ["eia_data"],
        "source_domain": "eia_database",
        "source_section": "n/a",
        "notes": "Requires source_trend('Coal') or generation_by_state('TX') across years. RAG has no state-level trend data.",
    },
    {
        "id": 13,
        "query": "Compare the generation mix of Texas, California, and Virginia in the most recent year.",
        "ground_truth": "Answerable from EIA data. TX: heavy gas/wind. CA: diverse with solar/gas. VA: gas/nuclear.",
        "difficulty": "quantitative",
        "required_tiers": ["eia_data"],
        "source_domain": "eia_database",
        "source_section": "n/a",
        "notes": "Requires state_comparison(['TX', 'CA', 'VA']). RAG corpus has no state-level mix data.",
    },
    {
        "id": 14,
        "query": "What share of US electricity came from renewable sources in the most recent year, and how does that compare to 2015?",
        "ground_truth": "Answerable from EIA data. ~24-25% in 2024. Significantly lower in 2015 (~13%). Domain 1 Section 1 has the 2024 figure for cross-check.",
        "difficulty": "quantitative",
        "required_tiers": ["eia_data", "narrative"],
        "source_domain": "eia_database + supply",
        "source_section": "n/a + 1",
        "notes": "Best answer combines EIA data (precise numbers) with Domain 1 narrative (context). Tests multi-tier synthesis.",
    },

    # ── Level 5: Synthesis / Adversarial (complex reasoning, traps) ────
    {
        "id": 15,
        "query": "Is adding 30 GW of solar the same as adding 30 GW of nuclear in terms of energy output? Explain quantitatively.",
        "ground_truth": "No. Nuclear at ~93% CF produces ~8.1 TWh/GW/year. Solar at ~23% CF produces ~2.0 TWh/GW/year. 30 GW solar ≈ 7-8 GW equivalent baseload. Domain 1 explicitly warns against this confusion. Plus solar only generates during daytime.",
        "difficulty": "synthesis",
        "required_tiers": ["narrative"],
        "source_domain": "supply",
        "source_section": "1",
        "notes": "Domain 1 Section 1 has explicit discussion of capacity vs generation. Tests whether system retrieves the right explanatory passage vs just a number.",
    },
    {
        "id": 16,
        "query": "If I add 10 GW of battery storage to 10 GW of solar, how much total generation capacity do I have?",
        "ground_truth": "10 GW of generation (with better utilization), NOT 20 GW. BESS time-shifts energy but produces zero net energy. Domain 1 has explicit DATA NOTE warning against this exact error.",
        "difficulty": "synthesis",
        "required_tiers": ["narrative"],
        "source_domain": "supply",
        "source_section": "2",
        "notes": "Adversarial: the naive answer is 20 GW. Domain 1 Section 2 has a DATA NOTE and explicit warning. Tests whether system retrieves the corrective information.",
    },
    {
        "id": 17,
        "query": "What is MOFmaker's value proposition and why does the current energy market make it more urgent than 5 years ago?",
        "ground_truth": "MOF dehumidification decouples latent and sensible cooling, improving chiller COP by 30-40%. In 2021, flat demand made it a cost play. Now: demand inflection (broken flat assumption), constrained supply (queue bottleneck), rising GPU density, PUE/WUE tradeoff. MOFmaker shifts from efficiency to capacity play.",
        "difficulty": "synthesis",
        "required_tiers": ["narrative"],
        "source_domain": "multiple",  # mof_cooling + demand + supply
        "source_section": "multiple",
        "notes": "Requires synthesizing Domain 4.5 (MOF technology), Domain 2 (demand inflection), Domain 1 (supply constraints). The hardest single-query test.",
    },
    {
        "id": 18,
        "query": "Where does Domain 4 duplicate information already covered in Domains 1-3?",
        "ground_truth": "The overlap audit identifies: Section 1.2 (interconnection reform), 2.1 (PPA pricing), 2.2 (PJM capacity), 2.3 (utility capital), 4.1 (chip efficiency), 5.2 (water restrictions), 5.3 (rising costs) as CONDENSE/DELETE candidates. Sections 1.1, 1.3, 1.4, 3.1, 3.2, 4.2, 4.3, 5.1/5.4 are KEEP.",
        "difficulty": "synthesis",
        "required_tiers": ["narrative"],
        "source_domain": "meta",
        "source_section": "overlap_audit",
        "notes": "Tests whether system can find and use the meta-document (overlap audit). RAG might retrieve Domain 4 content instead of the audit about Domain 4.",
    },
    {
        "id": 19,
        "query": "How much electricity does Texas generate from wind, and how does that compare to the national interconnection queue for wind?",
        "ground_truth": "TX wind generation from EIA data (~TWh). National wind queue: 271 GW (-26% YoY) from Domain 1 Section 3. Synthesis: TX is a major wind state but queue is shrinking as focus shifts to solar and gas.",
        "difficulty": "synthesis",
        "required_tiers": ["eia_data", "narrative"],
        "source_domain": "eia_database + supply",
        "source_section": "n/a + 3",
        "notes": "Requires combining EIA structured data with narrative corpus. Best test of multi-tier agentic search.",
    },
    {
        "id": 20,
        "query": "What are the key supply chain bottlenecks that could delay new generation capacity, and how do they affect each technology differently?",
        "ground_truth": "Transformers (2-4 year lead times, 80% import share), gas turbines (GE Vernova 80 GW backlog, 3-4 year lead), HALEU fuel for advanced nuclear (near-zero supply), solar panels (anti-circumvention tariffs, SE Asia dependence), construction labor (500K+ gap). Each affects different technologies differently — nuclear faces HALEU + NRC delays, solar faces trade policy, gas faces turbine backlog, all face transformers.",
        "difficulty": "synthesis",
        "required_tiers": ["narrative"],
        "source_domain": "supply",
        "source_section": "9",
        "notes": "Domain 1 Section 9 covers all bottlenecks. Tests whether system retrieves a comprehensive answer from a long, multi-subsection passage.",
    },
]


def get_queries_by_difficulty(difficulty: str = None) -> list:
    """Return queries, optionally filtered by difficulty level."""
    if difficulty is None:
        return TEST_QUERIES
    return [q for q in TEST_QUERIES if q["difficulty"] == difficulty]


def get_query_by_id(query_id: int) -> dict:
    """Return a single query by ID."""
    for q in TEST_QUERIES:
        if q["id"] == query_id:
            return q
    return None


if __name__ == "__main__":
    print(f"Total queries: {len(TEST_QUERIES)}")
    for level in ["simple_factual", "table_lookup", "cross_domain", "quantitative", "synthesis"]:
        qs = get_queries_by_difficulty(level)
        print(f"  {level}: {len(qs)} queries")
    
    print("\nQueries requiring EIA data:")
    for q in TEST_QUERIES:
        if "eia_data" in q["required_tiers"]:
            print(f"  Q{q['id']}: {q['query'][:60]}...")

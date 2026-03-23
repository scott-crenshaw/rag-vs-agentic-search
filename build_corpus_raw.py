"""
Module 5 — Phase 2 Raw Corpus Builder
=======================================
Chunks raw fetched sources into documents with metadata.
Unlike Phase 1's build_corpus.py (which processed clean, synthesized domain papers),
this preserves the heterogeneity and messiness of raw original sources.

Chunking rules:
  - Under 2,000 words: keep as single document
  - Over 2,000 words: split at ## headers or major section boundaries
  - No clear boundaries: split at ~1,500 word intervals at paragraph breaks

Output structure (mirrors Phase 1 for system compatibility):
  corpus_raw/narrative/   — chunked documents with YAML frontmatter
  corpus_raw/tables/      — (empty, raw sources don't have extracted tables)
  corpus_raw/metadata/    — corpus_index.json
"""

import json
import re
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
_base = Path(__file__).parent
RAW_SOURCES_DIR = _base / "raw_sources"
CORPUS_DIR = _base / "corpus_raw"
NARRATIVE_DIR = CORPUS_DIR / "narrative"
TABLES_DIR = CORPUS_DIR / "tables"
METADATA_DIR = CORPUS_DIR / "metadata"

TARGET_CHUNK_WORDS = 1500
MAX_SINGLE_DOC_WORDS = 2000


def parse_yaml_frontmatter(text: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and body from a raw source file."""
    metadata = {}
    body = text

    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            yaml_block = text[3:end].strip()
            body = text[end + 3:].strip()
            for line in yaml_block.split("\n"):
                if ":" in line:
                    key, _, val = line.partition(":")
                    metadata[key.strip()] = val.strip()

    return metadata, body


def split_at_headers(body: str) -> list[str]:
    """Split text at ## (h2) header boundaries."""
    parts = re.split(r'\n(?=## )', body)
    return [p.strip() for p in parts if p.strip()]


def split_at_paragraph_breaks(body: str, target_words: int = TARGET_CHUNK_WORDS) -> list[str]:
    """Split text at paragraph breaks, targeting ~target_words per chunk."""
    paragraphs = re.split(r'\n\s*\n', body)
    chunks = []
    current_chunk = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        if current_words + para_words > target_words and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [para]
            current_words = para_words
        else:
            current_chunk.append(para)
            current_words += para_words

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def chunk_source(metadata: dict, body: str) -> list[dict]:
    """
    Chunk a raw source into one or more documents.

    Returns list of {content, chunk_index, word_count, ...} dicts.
    """
    word_count = len(body.split())

    # Under threshold: keep as single document
    if word_count <= MAX_SINGLE_DOC_WORDS:
        return [{
            "content": body,
            "chunk_index": 0,
            "word_count": word_count,
            "total_chunks": 1,
        }]

    # Try splitting at ## headers first
    header_parts = split_at_headers(body)
    if len(header_parts) > 1:
        chunks = []
        for i, part in enumerate(header_parts):
            chunks.append({
                "content": part,
                "chunk_index": i,
                "word_count": len(part.split()),
                "total_chunks": len(header_parts),
            })
        return chunks

    # No clear headers: split at paragraph breaks
    para_parts = split_at_paragraph_breaks(body)
    chunks = []
    for i, part in enumerate(para_parts):
        chunks.append({
            "content": part,
            "chunk_index": i,
            "word_count": len(part.split()),
            "total_chunks": len(para_parts),
        })
    return chunks


def extract_entities_raw(text: str) -> list[str]:
    """Pull out key entities from raw source text (same approach as Phase 1)."""
    entities = set()

    for source in ["natural gas", "coal", "nuclear", "solar", "wind", "hydro",
                    "geothermal", "biomass", "battery", "storage", "BESS"]:
        if source.lower() in text.lower():
            entities.add(source.title() if source != "BESS" else "BESS")

    for org in ["EIA", "FERC", "LBNL", "DOE", "NREL", "PJM", "ERCOT", "CAISO",
                "NRC", "IEA", "EPRI", "NuScale", "TerraPower", "Kairos",
                "GE Vernova", "Holtec", "MOFmaker", "ASHRAE", "Lazard",
                "NVIDIA", "MOF", "OBBBA", "IRA", "SMR"]:
        if org in text:
            entities.add(org)

    for metric in ["PUE", "WUE", "LCOE", "COP", "TWh", "GW", "MW", "MWh",
                    "capacity factor", "PPA", "HALEU"]:
        if metric in text:
            entities.add(metric)

    return sorted(entities)


def build_raw_corpus():
    """Main corpus builder for raw sources."""
    NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    all_docs = []
    doc_id = 0

    # Get all raw source files
    raw_files = sorted([
        f for f in RAW_SOURCES_DIR.iterdir()
        if f.suffix == ".md" and f.name.startswith("raw_")
    ])

    print("=" * 60)
    print("Building Phase 2 Raw Corpus")
    print(f"Raw sources: {len(raw_files)} files")
    print("=" * 60)

    for raw_file in raw_files:
        text = raw_file.read_text(encoding="utf-8")
        metadata, body = parse_yaml_frontmatter(text)

        if not body.strip():
            print(f"  SKIP: {raw_file.name} — empty body")
            continue

        source_name = metadata.get("source_name", raw_file.stem)
        source_type = metadata.get("source_type", "unknown")
        url = metadata.get("url", "")
        fetch_date = metadata.get("fetch_date", "2026-03-23")

        # Chunk the source
        chunks = chunk_source(metadata, body)
        print(f"\n  Processing: {raw_file.name} ({source_name})")
        print(f"    → {len(chunks)} chunk(s), {sum(c['word_count'] for c in chunks)} words")

        for chunk in chunks:
            doc_id += 1
            # Create a filename-safe version of source name
            safe_name = re.sub(r'[^a-z0-9]+', '_', source_name.lower())[:40].strip('_')
            doc_filename = f"doc_{doc_id:03d}_{safe_name}_c{chunk['chunk_index']}.md"

            # Write the narrative chunk — preserving raw content as-is
            narrative_path = NARRATIVE_DIR / doc_filename
            with open(narrative_path, "w") as f:
                f.write("---\n")
                f.write(f"doc_id: {doc_id}\n")
                f.write(f"source_name: {source_name}\n")
                f.write(f"source_type: {source_type}\n")
                f.write(f"url: {url}\n")
                f.write(f"chunk_index: {chunk['chunk_index']}\n")
                f.write(f"total_chunks: {chunk['total_chunks']}\n")
                f.write(f"word_count: {chunk['word_count']}\n")
                f.write(f"fetch_date: {fetch_date}\n")
                f.write("---\n\n")
                f.write(chunk["content"])

            # Extract entities
            entities = extract_entities_raw(chunk["content"])

            # Build metadata entry
            meta = {
                "doc_id": doc_id,
                "filename": doc_filename,
                "source_name": source_name,
                "source_type": source_type,
                "url": url,
                "chunk_index": chunk["chunk_index"],
                "total_chunks": chunk["total_chunks"],
                "word_count": chunk["word_count"],
                "fetch_date": fetch_date,
                "entities": entities,
                "has_tables": bool(re.search(r'\|.*\|.*\|', chunk["content"])),
                "has_data_notes": False,
                # Compatibility fields for Phase 1 systems
                "domain": source_type,
                "domain_number": 0,
                "domain_title": source_name,
                "section": str(chunk["chunk_index"]),
                "section_title": source_name + (f" (Part {chunk['chunk_index']+1})" if chunk["total_chunks"] > 1 else ""),
                "date": fetch_date,
                "doc_type": "raw_source",
                "tables": [],
            }
            all_docs.append(meta)

    # ── Save metadata index ────────────────────────────────────────────
    index_path = METADATA_DIR / "corpus_index.json"
    with open(index_path, "w") as f:
        json.dump({
            "total_docs": len(all_docs),
            "total_tables": 0,
            "documents": all_docs,
            "tables": [],
            "data_tiers": {
                "narrative": "Raw fetched source documents with YAML frontmatter — NOT synthesized",
                "tables": "No extracted tables (raw sources preserve inline formatting)",
                "eia_data": "Queryable EIA database via Python functions (generation, capacity, emissions by state/source/year, 1990-2024)",
            },
        }, f, indent=2)

    # ── Summary ────────────────────────────────────────────────────────
    total_words = sum(d["word_count"] for d in all_docs)
    by_type = {}
    for d in all_docs:
        t = d["source_type"]
        by_type[t] = by_type.get(t, 0) + 1

    print(f"\n{'=' * 60}")
    print(f"Raw corpus built:")
    print(f"  Total documents: {len(all_docs)}")
    print(f"  Total words:     {total_words:,}")
    print(f"  Metadata index:  {index_path}")
    print(f"\n  Documents by source type:")
    for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"    {t}: {c}")
    print(f"\n  + EIA queryable data (via fetch_eia_data.py functions)")

    return all_docs


if __name__ == "__main__":
    build_raw_corpus()

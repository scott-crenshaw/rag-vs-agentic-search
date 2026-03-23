"""
Module 5 — Agentic Search System
==================================
Instead of embedding-based retrieval, the agent gets tools and decides its own
search strategy. Available tools:

  1. search_by_metadata — Filter corpus by domain, section, entities, doc_type
  2. keyword_search — Grep across narrative docs for specific terms
  3. read_document — Load a specific document by ID
  4. read_table — Load a specific CSV table by ID
  5. query_eia_data — Run structured queries against the EIA database
  6. list_corpus — See what's available (metadata overview)

The agent can call tools iteratively: search → read → refine → search again.
"""

import json
import re
import time
import subprocess
from pathlib import Path
import anthropic

# ── Configuration ──────────────────────────────────────────────────────
_base = Path(__file__).parent
CORPUS_DIR = _base / "corpus"
NARRATIVE_DIR = CORPUS_DIR / "narrative"
TABLES_DIR = CORPUS_DIR / "tables"
METADATA_DIR = CORPUS_DIR / "metadata"

MODEL = "claude-sonnet-4-20250514"
MAX_TOOL_ROUNDS = 12  # Safety limit on agent loop depth


# ── Tool Definitions ───────────────────────────────────────────────────

TOOLS = [
    {
        "name": "list_corpus",
        "description": (
            "List available documents in the corpus with their metadata. "
            "Returns document IDs, domains, section titles, and key entities. "
            "Use this first to understand what's available before searching."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "domain_filter": {
                    "type": "string",
                    "description": "Optional: filter by domain (supply, demand, data_centers, trends, mof_cooling, meta)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "search_by_metadata",
        "description": (
            "Search the corpus index by structured metadata fields. "
            "Filter by domain, entity mentions, document type, or whether the doc has tables/data notes. "
            "Returns matching document summaries (not full content — use read_document for that)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "description": "Filter by domain: supply, demand, data_centers, trends, mof_cooling, meta",
                },
                "entity": {
                    "type": "string",
                    "description": "Filter by entity mentioned in the section (e.g., 'ERCOT', 'PJM', 'Nuclear', 'Solar', 'PUE', 'SMR')",
                },
                "has_tables": {
                    "type": "boolean",
                    "description": "If true, return only sections containing data tables",
                },
                "has_data_notes": {
                    "type": "boolean",
                    "description": "If true, return only sections with DATA NOTE annotations",
                },
                "doc_type": {
                    "type": "string",
                    "description": "Filter by document type: research, audit, review",
                },
                "min_words": {
                    "type": "integer",
                    "description": "Minimum word count for returned sections",
                },
            },
            "required": [],
        },
    },
    {
        "name": "keyword_search",
        "description": (
            "Search across all narrative documents for a keyword or phrase. "
            "Returns matching document IDs and the lines containing the keyword. "
            "Good for finding specific facts, numbers, or named entities."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Keyword or phrase to search for (case-insensitive)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching documents to return (default: 5)",
                },
            },
            "required": ["keyword"],
        },
    },
    {
        "name": "read_document",
        "description": (
            "Read the full content of a specific narrative document by its doc_id. "
            "Use after search_by_metadata or keyword_search to get full context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "integer",
                    "description": "The document ID to read (from search results or list_corpus)",
                },
            },
            "required": ["doc_id"],
        },
    },
    {
        "name": "read_table",
        "description": (
            "Read the full content of a CSV table by its table_id. "
            "Tables contain structured data extracted from the narrative documents."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "table_id": {
                    "type": "integer",
                    "description": "The table ID to read (from search_by_metadata results)",
                },
            },
            "required": ["table_id"],
        },
    },
    {
        "name": "query_eia_data",
        "description": (
            "Query the EIA electricity database for structured data on US generation, "
            "capacity, and emissions by state, source, and year (1990-2024). "
            "Available query types:\n"
            "  - national_mix: National generation mix for a given year\n"
            "  - generation_by_state: Generation by source for a specific state and year\n"
            "  - generation_by_source: Top states for a specific energy source\n"
            "  - source_trend: National generation trend for a source over time\n"
            "  - state_comparison: Compare generation mix across multiple states\n"
            "This data is NOT available in the narrative corpus — it comes from "
            "EIA's official statistical database."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": ["national_mix", "generation_by_state", "generation_by_source",
                             "source_trend", "state_comparison"],
                    "description": "Type of EIA data query",
                },
                "state": {
                    "type": "string",
                    "description": "Two-letter state code (e.g., 'TX', 'CA', 'VA') — for generation_by_state",
                },
                "states": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of state codes — for state_comparison",
                },
                "source": {
                    "type": "string",
                    "description": "Energy source (e.g., 'Solar', 'Wind', 'Coal', 'Natural Gas', 'Nuclear') — for generation_by_source, source_trend",
                },
                "year": {
                    "type": "integer",
                    "description": "Specific year (1990-2024). Omit for most recent.",
                },
                "start_year": {
                    "type": "integer",
                    "description": "Start year for source_trend (default: 2010)",
                },
            },
            "required": ["query_type"],
        },
    },
]


# ── Tool Implementations ──────────────────────────────────────────────

def load_corpus_index() -> dict:
    """Load the corpus metadata index."""
    index_path = METADATA_DIR / "corpus_index.json"
    with open(index_path) as f:
        return json.load(f)


def handle_list_corpus(params: dict) -> str:
    """List corpus documents with optional domain filter."""
    index = load_corpus_index()
    docs = index["documents"]
    
    domain_filter = params.get("domain_filter")
    if domain_filter:
        docs = [d for d in docs if d["domain"] == domain_filter]
    
    lines = [f"Corpus: {index['total_docs']} documents, {index['total_tables']} tables\n"]
    lines.append("Available domains: supply, demand, data_centers, trends, mof_cooling, meta\n")
    
    for doc in docs:
        entities_str = ", ".join(doc.get("entities", [])[:5])
        tables_str = f" [{len(doc.get('tables', []))} tables]" if doc.get("tables") else ""
        lines.append(
            f"  doc_id={doc['doc_id']} | {doc['domain']} s{doc['section']} | "
            f"{doc['section_title'][:50]} | {doc['word_count']}w{tables_str}"
            f"{' | entities: ' + entities_str if entities_str else ''}"
        )
    
    lines.append(f"\n+ EIA queryable database (generation, capacity by state/source/year 1990-2024)")
    return "\n".join(lines)


def handle_search_by_metadata(params: dict) -> str:
    """Filter corpus by metadata fields."""
    index = load_corpus_index()
    docs = index["documents"]
    tables = index["tables"]
    
    # Apply filters
    if params.get("domain"):
        docs = [d for d in docs if d["domain"] == params["domain"]]
    if params.get("entity"):
        entity = params["entity"]
        docs = [d for d in docs if entity in d.get("entities", [])]
    if params.get("has_tables") is True:
        docs = [d for d in docs if d.get("has_tables", False)]
    if params.get("has_data_notes") is True:
        docs = [d for d in docs if d.get("has_data_notes", False)]
    if params.get("doc_type"):
        docs = [d for d in docs if d.get("doc_type") == params["doc_type"]]
    if params.get("min_words"):
        docs = [d for d in docs if d.get("word_count", 0) >= params["min_words"]]
    
    if not docs:
        return "No documents matched your filters."
    
    lines = [f"Found {len(docs)} matching documents:\n"]
    for doc in docs:
        # Find associated tables
        doc_tables = [t for t in tables if t["source_doc_id"] == doc["doc_id"]]
        table_info = ""
        if doc_tables:
            table_info = f"\n    Tables: " + ", ".join(
                f"table_id={t['table_id']} ({t['caption'][:40]})" for t in doc_tables
            )
        
        lines.append(
            f"  doc_id={doc['doc_id']} | {doc['domain']} s{doc['section']} | "
            f"{doc['section_title']} | {doc['word_count']}w"
            f"{table_info}"
        )
    
    return "\n".join(lines)


def handle_keyword_search(params: dict) -> str:
    """Grep across narrative docs for a keyword."""
    keyword = params["keyword"]
    max_results = params.get("max_results", 5)
    
    results = []
    for filepath in sorted(NARRATIVE_DIR.iterdir()):
        if not filepath.suffix == ".md":
            continue
        
        content = filepath.read_text()
        lines = content.split('\n')
        matches = []
        for i, line in enumerate(lines):
            if keyword.lower() in line.lower():
                # Include surrounding context
                start = max(0, i - 1)
                end = min(len(lines), i + 2)
                context = "\n".join(lines[start:end]).strip()
                matches.append(context)
        
        if matches:
            # Extract doc_id from frontmatter
            doc_id_match = re.search(r'doc_id: (\d+)', content)
            doc_id = int(doc_id_match.group(1)) if doc_id_match else "?"
            
            domain_match = re.search(r'domain: (\w+)', content)
            domain = domain_match.group(1) if domain_match else "?"
            
            title_match = re.search(r'section_title: (.+)', content)
            title = title_match.group(1) if title_match else filepath.name
            
            results.append({
                "doc_id": doc_id,
                "domain": domain,
                "title": title,
                "match_count": len(matches),
                "first_matches": matches[:2],  # Limit context per doc
            })
    
    # Sort by match count, return top N
    results.sort(key=lambda x: -x["match_count"])
    results = results[:max_results]
    
    if not results:
        return f"No documents contain '{keyword}'."
    
    lines = [f"Found '{keyword}' in {len(results)} documents:\n"]
    for r in results:
        lines.append(f"  doc_id={r['doc_id']} | {r['domain']} | {r['title']} | {r['match_count']} matches")
        for m in r["first_matches"]:
            # Truncate long matches
            truncated = m[:200] + "..." if len(m) > 200 else m
            lines.append(f"    > {truncated}")
    
    return "\n".join(lines)


def handle_read_document(params: dict) -> str:
    """Read full content of a document by ID."""
    doc_id = params["doc_id"]
    
    # Find the file
    for filepath in NARRATIVE_DIR.iterdir():
        content = filepath.read_text()
        id_match = re.search(r'doc_id: (\d+)', content)
        if id_match and int(id_match.group(1)) == doc_id:
            # Strip frontmatter for cleaner reading
            if content.startswith("---"):
                end = content.find("---", 3)
                if end != -1:
                    content = content[end + 3:].strip()
            return content
    
    return f"Document with doc_id={doc_id} not found."


def handle_read_table(params: dict) -> str:
    """Read a CSV table by ID."""
    table_id = params["table_id"]
    
    index = load_corpus_index()
    for table in index["tables"]:
        if table["table_id"] == table_id:
            filepath = TABLES_DIR / table["filename"]
            if filepath.exists():
                content = filepath.read_text()
                return (
                    f"Table: {table.get('caption', 'untitled')}\n"
                    f"From: {table.get('section_title', '?')}\n"
                    f"Columns: {', '.join(table.get('headers', []))}\n\n"
                    f"{content}"
                )
    
    return f"Table with table_id={table_id} not found."


def handle_query_eia_data(params: dict) -> str:
    """
    Execute an EIA data query by running Python code.
    We generate and run a small script that uses fetch_eia_data.py functions.
    """
    query_type = params["query_type"]
    
    # Build the Python code to execute
    # Look for fetch_eia_data.py in several locations
    eia_script_path = _base / "fetch_eia_data.py"
    if not eia_script_path.exists():
        eia_script_path = _base / "source_docs" / "fetch_eia_data.py"
    if not eia_script_path.exists():
        return "Error: fetch_eia_data.py not found. Place it in the module5 directory and run it to download EIA data."
    
    code_lines = [
        "import sys",
        f"sys.path.insert(0, '{eia_script_path.parent}')",
        "from fetch_eia_data import *",
        "",
    ]
    
    if query_type == "national_mix":
        year = params.get("year", "None")
        code_lines.append(f"result = national_mix({year})")
        code_lines.append("if result is not None: print(result.to_string(index=False))")
        code_lines.append("else: print('Data not available. Run fetch_eia_data.py first to download EIA data.')")
    
    elif query_type == "generation_by_state":
        state = params.get("state", "TX")
        year = params.get("year", "None")
        code_lines.append(f"result = generation_by_state('{state}', {year})")
        code_lines.append("if result is not None and len(result) > 0:")
        code_lines.append("    print(result[['source', 'generation_twh']].to_string(index=False))")
        code_lines.append("else: print('Data not available. Run fetch_eia_data.py first.')")
    
    elif query_type == "generation_by_source":
        source = params.get("source", "Solar")
        year = params.get("year", "None")
        code_lines.append(f"result = generation_by_source('{source}', {year})")
        code_lines.append("if result is not None and len(result) > 0:")
        code_lines.append("    print(result[['state', 'generation_twh']].to_string(index=False))")
        code_lines.append("else: print('Data not available. Run fetch_eia_data.py first.')")
    
    elif query_type == "source_trend":
        source = params.get("source", "Solar")
        start_year = params.get("start_year", 2010)
        code_lines.append(f"result = source_trend('{source}', start_year={start_year})")
        code_lines.append("if result is not None: print(result.to_string(index=False))")
        code_lines.append("else: print('Data not available. Run fetch_eia_data.py first.')")
    
    elif query_type == "state_comparison":
        states = params.get("states", ["TX", "CA", "VA"])
        year = params.get("year", "None")
        states_str = str(states)
        code_lines.append(f"result = state_comparison({states_str}, {year})")
        code_lines.append("if result is not None: print(result.to_string())")
        code_lines.append("else: print('Data not available. Run fetch_eia_data.py first.')")
    
    else:
        return f"Unknown query_type: {query_type}"
    
    # Execute the code
    code = "\n".join(code_lines)
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True, text=True, timeout=15,
        )
        output = result.stdout.strip()
        if result.stderr and not output:
            output = f"Error: {result.stderr.strip()[:300]}"
        if not output:
            output = "Query returned no results. The EIA data files may need to be downloaded first (run fetch_eia_data.py)."
        return output
    except subprocess.TimeoutExpired:
        return "Query timed out after 15 seconds."
    except Exception as e:
        return f"Error executing EIA query: {e}"


# ── Tool Router ────────────────────────────────────────────────────────

TOOL_HANDLERS = {
    "list_corpus": handle_list_corpus,
    "search_by_metadata": handle_search_by_metadata,
    "keyword_search": handle_keyword_search,
    "read_document": handle_read_document,
    "read_table": handle_read_table,
    "query_eia_data": handle_query_eia_data,
}


# ── Agentic Search Agent ──────────────────────────────────────────────

class AgenticSearchSystem:
    def __init__(self):
        self.client = anthropic.Anthropic()
    
    def answer(self, query: str) -> dict:
        """Run the agentic search loop: agent decides tools, retrieves, answers."""
        start_time = time.time()
        
        system_prompt = (
            "You are a US energy market research analyst with access to a corpus of "
            "research documents and a structured EIA electricity database. "
            "Your job is to answer questions accurately using the tools available.\n\n"
            "STRATEGY:\n"
            "1. Start by understanding what information you need\n"
            "2. Use list_corpus or search_by_metadata to find relevant documents\n"
            "3. Use read_document or read_table to get full content\n"
            "4. Use query_eia_data for specific statistical data (generation, capacity by state/source/year)\n"
            "5. Use keyword_search to find specific facts or numbers\n"
            "6. Synthesize information from multiple sources when needed\n\n"
            "CRITICAL ANSWERING RULES:\n"
            "- After 3-4 tool calls, STOP searching and ANSWER with what you have.\n"
            "- A good partial answer is infinitely better than no answer.\n"
            "- Do NOT keep searching for perfect information. Use what you've found.\n"
            "- If a tool returns no results, move on to a different approach or answer without that data.\n"
            "- If you've read 2+ documents on the topic, you have enough to answer.\n\n"
            "Be precise with numbers. Cite which documents/tables you used. "
            "If you can't find information, say what you know and note what's missing."
        )
        
        messages = [{"role": "user", "content": query}]
        tool_calls_log = []
        total_input_tokens = 0
        total_output_tokens = 0
        
        for round_num in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=MODEL,
                max_tokens=2000,
                system=system_prompt,
                tools=TOOLS,
                messages=messages,
            )
            
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens
            
            # Check if the agent is done (no more tool calls)
            if response.stop_reason == "end_turn":
                # Extract final answer
                answer_text = ""
                for block in response.content:
                    if block.type == "text":
                        answer_text += block.text
                
                return {
                    "system": "agentic",
                    "query": query,
                    "answer": answer_text,
                    "tool_calls": tool_calls_log,
                    "num_tool_calls": len(tool_calls_log),
                    "num_rounds": round_num + 1,
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "total_time_s": round(time.time() - start_time, 3),
                }
            
            # Process tool calls
            # Append assistant message with all content blocks
            messages.append({"role": "assistant", "content": response.content})
            
            # Build tool results
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tool_name = block.name
                    tool_input = block.input
                    tool_id = block.id
                    
                    # Execute the tool
                    handler = TOOL_HANDLERS.get(tool_name)
                    if handler:
                        result = handler(tool_input)
                    else:
                        result = f"Unknown tool: {tool_name}"
                    
                    # Truncate very long results to manage context
                    if len(result) > 3000:
                        result = result[:3000] + f"\n\n[... truncated, {len(result)} total chars]"
                    
                    tool_calls_log.append({
                        "round": round_num + 1,
                        "tool": tool_name,
                        "input": tool_input,
                        "result_length": len(result),
                    })
                    
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": result,
                    })
            
            if tool_results:
                messages.append({"role": "user", "content": tool_results})
        
        # If we hit the round limit, extract whatever we have
        return {
            "system": "agentic",
            "query": query,
            "answer": "[Agent hit maximum tool rounds without producing a final answer]",
            "tool_calls": tool_calls_log,
            "num_tool_calls": len(tool_calls_log),
            "num_rounds": MAX_TOOL_ROUNDS,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_time_s": round(time.time() - start_time, 3),
        }


def main():
    """Test the agentic search system with a sample query."""
    agent = AgenticSearchSystem()
    
    query = "How much electricity did the US generate in 2024?"
    print(f"Test query: {query}")
    print("-" * 40)
    
    result = agent.answer(query)
    print(f"Answer: {result['answer'][:400]}...")
    print(f"\nTool calls ({result['num_tool_calls']}):")
    for tc in result['tool_calls']:
        print(f"  Round {tc['round']}: {tc['tool']}({json.dumps(tc['input'])[:80]}) → {tc['result_length']} chars")
    print(f"\nTokens: {result['input_tokens']} in / {result['output_tokens']} out")
    print(f"Time: {result['total_time_s']}s over {result['num_rounds']} rounds")


if __name__ == "__main__":
    main()

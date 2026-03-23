"""
Module 5 — Comparison Harness
===============================
Runs both RAG and agentic search on all 20 test queries.
Scores answers using Claude-as-judge + deterministic checks.
Produces results JSON and a summary report.

Usage:
  python run_comparison.py                  # Run all 20 queries
  python run_comparison.py --queries 1,2,3  # Run specific queries
  python run_comparison.py --dry-run        # Run query 1 only
  python run_comparison.py --score-only     # Re-score existing results
"""

import argparse
import json
import time
import sys
from pathlib import Path

import anthropic

from test_queries import TEST_QUERIES, get_query_by_id
from rag_system import RAGSystem
from agentic_system import AgenticSearchSystem

# ── Configuration ──────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_FILE = RESULTS_DIR / "comparison_results.json"
JUDGE_MODEL = "claude-sonnet-4-20250514"


# ── Judge ──────────────────────────────────────────────────────────────

def judge_answer(query_info: dict, answer: str, system_name: str) -> dict:
    """
    Score an answer using Claude-as-judge.
    
    Returns:
      accuracy: 0-5 (factual correctness vs ground truth)
      completeness: 0-5 (how much of the ground truth is covered)
      precision: 0-5 (cites specific numbers/sources, not vague)
      reasoning: brief explanation of scores
    """
    client = anthropic.Anthropic()
    
    judge_prompt = f"""You are evaluating an AI system's answer to an energy market research question.

QUERY: {query_info['query']}

GROUND TRUTH (what a correct answer should include):
{query_info['ground_truth']}

SYSTEM ANSWER ({system_name}):
{answer}

Score the answer on three dimensions (0-5 each):

1. ACCURACY (0-5): Are the specific facts, numbers, and claims correct?
   0 = completely wrong or fabricated
   3 = mostly correct but some errors
   5 = fully accurate, all facts verified

2. COMPLETENESS (0-5): Does the answer cover all key points from the ground truth?
   0 = misses everything important
   3 = covers main point but misses details
   5 = comprehensive, covers all key elements

3. PRECISION (0-5): Does the answer cite specific numbers, sources, or evidence?
   0 = vague generalities only
   3 = some specific claims but also vague areas
   5 = precise throughout with specific data

Respond ONLY in this JSON format:
{{"accuracy": <0-5>, "completeness": <0-5>, "precision": <0-5>, "reasoning": "<brief explanation>"}}"""

    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    
    text = response.content[0].text.strip()
    
    # Parse JSON from response
    try:
        # Handle possible markdown code fences
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        scores = json.loads(text)
    except json.JSONDecodeError:
        scores = {
            "accuracy": -1,
            "completeness": -1,
            "precision": -1,
            "reasoning": f"Failed to parse judge response: {text[:200]}",
        }
    
    scores["judge_input_tokens"] = response.usage.input_tokens
    scores["judge_output_tokens"] = response.usage.output_tokens
    
    return scores


# ── Runner ─────────────────────────────────────────────────────────────

def run_comparison(query_ids: list[int] = None, score: bool = True):
    """Run both systems on specified queries and optionally score them."""
    
    if query_ids is None:
        queries = TEST_QUERIES
    else:
        queries = [get_query_by_id(qid) for qid in query_ids]
        queries = [q for q in queries if q is not None]
    
    print(f"{'=' * 70}")
    print(f"Module 5 — RAG vs Agentic Search Comparison")
    print(f"{'=' * 70}")
    print(f"Queries: {len(queries)}")
    print(f"Systems: RAG (embedding retrieval) vs Agentic (tool-based search)")
    print(f"Model: {JUDGE_MODEL}")
    print()
    
    # Initialize systems
    print("Initializing RAG system...")
    rag = RAGSystem()
    rag.build_index()
    print()
    
    print("Initializing Agentic Search system...")
    agentic = AgenticSearchSystem()
    print()
    
    results = []
    
    for i, query_info in enumerate(queries):
        qid = query_info["id"]
        print(f"{'─' * 70}")
        print(f"Query {qid}/{len(TEST_QUERIES)}: {query_info['query'][:70]}...")
        print(f"  Difficulty: {query_info['difficulty']} | Required tiers: {query_info['required_tiers']}")
        
        result = {
            "query_id": qid,
            "query": query_info["query"],
            "difficulty": query_info["difficulty"],
            "required_tiers": query_info["required_tiers"],
            "ground_truth": query_info["ground_truth"],
        }
        
        # ── Run RAG ────────────────────────────────────────────────────
        print(f"  Running RAG...", end="", flush=True)
        try:
            rag_result = rag.answer(query_info["query"])
            result["rag"] = {
                "answer": rag_result["answer"],
                "input_tokens": rag_result["input_tokens"],
                "output_tokens": rag_result["output_tokens"],
                "total_time_s": rag_result["total_time_s"],
                "retrieved_docs": rag_result["retrieved_docs"],
            }
            print(f" done ({rag_result['input_tokens']}+{rag_result['output_tokens']} tokens, {rag_result['total_time_s']}s)")
        except Exception as e:
            result["rag"] = {"answer": f"ERROR: {e}", "input_tokens": 0, "output_tokens": 0, "total_time_s": 0}
            print(f" ERROR: {e}")
        
        # ── Run Agentic ────────────────────────────────────────────────
        print(f"  Running Agentic...", end="", flush=True)
        try:
            agent_result = agentic.answer(query_info["query"])
            result["agentic"] = {
                "answer": agent_result["answer"],
                "input_tokens": agent_result["input_tokens"],
                "output_tokens": agent_result["output_tokens"],
                "total_time_s": agent_result["total_time_s"],
                "num_tool_calls": agent_result["num_tool_calls"],
                "num_rounds": agent_result["num_rounds"],
                "tool_calls": agent_result["tool_calls"],
            }
            print(f" done ({agent_result['input_tokens']}+{agent_result['output_tokens']} tokens, "
                  f"{agent_result['num_tool_calls']} tools, {agent_result['total_time_s']}s)")
        except Exception as e:
            result["agentic"] = {"answer": f"ERROR: {e}", "input_tokens": 0, "output_tokens": 0, "total_time_s": 0, "num_tool_calls": 0}
            print(f" ERROR: {e}")
        
        # ── Score both answers ─────────────────────────────────────────
        if score and result.get("rag", {}).get("answer", "").startswith("ERROR") is False:
            print(f"  Scoring...", end="", flush=True)
            try:
                rag_scores = judge_answer(query_info, result["rag"]["answer"], "RAG")
                result["rag"]["scores"] = rag_scores
                
                agentic_scores = judge_answer(query_info, result["agentic"]["answer"], "Agentic Search")
                result["agentic"]["scores"] = agentic_scores
                
                rag_total = rag_scores.get("accuracy", 0) + rag_scores.get("completeness", 0) + rag_scores.get("precision", 0)
                agent_total = agentic_scores.get("accuracy", 0) + agentic_scores.get("completeness", 0) + agentic_scores.get("precision", 0)
                
                winner = "RAG" if rag_total > agent_total else "Agentic" if agent_total > rag_total else "Tie"
                result["winner"] = winner
                
                print(f" RAG={rag_total}/15, Agentic={agent_total}/15 → {winner}")
            except Exception as e:
                print(f" scoring error: {e}")
                result["winner"] = "scoring_error"
        
        results.append(result)
        
        # Save incrementally
        with open(RESULTS_FILE, 'w') as f:
            json.dump(results, f, indent=2)
    
    # ── Generate Summary ───────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    
    generate_summary(results)
    
    return results


def generate_summary(results: list):
    """Print and save a summary of the comparison results."""
    
    # Aggregate scores
    rag_scores = {"accuracy": [], "completeness": [], "precision": []}
    agent_scores = {"accuracy": [], "completeness": [], "precision": []}
    rag_tokens = {"input": 0, "output": 0}
    agent_tokens = {"input": 0, "output": 0}
    rag_times = []
    agent_times = []
    agent_tool_calls = []
    winners = {"RAG": 0, "Agentic": 0, "Tie": 0}
    
    # By difficulty
    by_difficulty = {}
    
    for r in results:
        diff = r["difficulty"]
        if diff not in by_difficulty:
            by_difficulty[diff] = {"RAG": 0, "Agentic": 0, "Tie": 0, "count": 0}
        by_difficulty[diff]["count"] += 1
        
        if "scores" in r.get("rag", {}):
            for dim in ["accuracy", "completeness", "precision"]:
                s = r["rag"]["scores"].get(dim, -1)
                if s >= 0:
                    rag_scores[dim].append(s)
        
        if "scores" in r.get("agentic", {}):
            for dim in ["accuracy", "completeness", "precision"]:
                s = r["agentic"]["scores"].get(dim, -1)
                if s >= 0:
                    agent_scores[dim].append(s)
        
        rag_tokens["input"] += r.get("rag", {}).get("input_tokens", 0)
        rag_tokens["output"] += r.get("rag", {}).get("output_tokens", 0)
        agent_tokens["input"] += r.get("agentic", {}).get("input_tokens", 0)
        agent_tokens["output"] += r.get("agentic", {}).get("output_tokens", 0)
        
        rag_times.append(r.get("rag", {}).get("total_time_s", 0))
        agent_times.append(r.get("agentic", {}).get("total_time_s", 0))
        agent_tool_calls.append(r.get("agentic", {}).get("num_tool_calls", 0))
        
        w = r.get("winner", "?")
        if w in winners:
            winners[w] += 1
            by_difficulty[diff][w] += 1
    
    # Print summary
    print(f"\nOverall Winners: RAG={winners['RAG']}, Agentic={winners['Agentic']}, Tie={winners['Tie']}")
    
    print(f"\nAverage Scores (out of 5):")
    print(f"  {'Dimension':<15} {'RAG':>6} {'Agentic':>8}")
    for dim in ["accuracy", "completeness", "precision"]:
        r_avg = sum(rag_scores[dim]) / len(rag_scores[dim]) if rag_scores[dim] else 0
        a_avg = sum(agent_scores[dim]) / len(agent_scores[dim]) if agent_scores[dim] else 0
        print(f"  {dim:<15} {r_avg:>6.2f} {a_avg:>8.2f}")
    
    rag_total_avg = sum(sum(v) for v in rag_scores.values()) / max(len(rag_scores["accuracy"]), 1) / 3
    agent_total_avg = sum(sum(v) for v in agent_scores.values()) / max(len(agent_scores["accuracy"]), 1) / 3
    print(f"  {'AVERAGE':<15} {rag_total_avg:>6.2f} {agent_total_avg:>8.2f}")
    
    print(f"\nToken Usage:")
    print(f"  RAG:     {rag_tokens['input']:>8,} input + {rag_tokens['output']:>6,} output = {rag_tokens['input'] + rag_tokens['output']:>8,} total")
    print(f"  Agentic: {agent_tokens['input']:>8,} input + {agent_tokens['output']:>6,} output = {agent_tokens['input'] + agent_tokens['output']:>8,} total")
    ratio = (agent_tokens['input'] + agent_tokens['output']) / max(rag_tokens['input'] + rag_tokens['output'], 1)
    print(f"  Agentic/RAG ratio: {ratio:.1f}x")
    
    print(f"\nTiming:")
    print(f"  RAG avg:     {sum(rag_times)/len(rag_times):.1f}s")
    print(f"  Agentic avg: {sum(agent_times)/len(agent_times):.1f}s")
    
    print(f"\nAgentic tool usage:")
    print(f"  Avg tool calls per query: {sum(agent_tool_calls)/len(agent_tool_calls):.1f}")
    print(f"  Max tool calls: {max(agent_tool_calls)}")
    
    print(f"\nWins by difficulty:")
    for diff, counts in sorted(by_difficulty.items()):
        print(f"  {diff:<20} RAG={counts['RAG']}, Agentic={counts['Agentic']}, Tie={counts['Tie']} (of {counts['count']})")
    
    # Save summary to file
    summary = {
        "total_queries": len(results),
        "winners": winners,
        "avg_scores": {
            "rag": {dim: sum(v)/len(v) if v else 0 for dim, v in rag_scores.items()},
            "agentic": {dim: sum(v)/len(v) if v else 0 for dim, v in agent_scores.items()},
        },
        "total_tokens": {"rag": rag_tokens, "agentic": agent_tokens},
        "avg_time_s": {
            "rag": sum(rag_times)/len(rag_times) if rag_times else 0,
            "agentic": sum(agent_times)/len(agent_times) if agent_times else 0,
        },
        "avg_tool_calls": sum(agent_tool_calls)/len(agent_tool_calls) if agent_tool_calls else 0,
        "by_difficulty": by_difficulty,
    }
    
    summary_path = RESULTS_DIR / "comparison_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {RESULTS_FILE}")
    print(f"Summary saved to: {summary_path}")


# ── Main ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 5 — RAG vs Agentic Search Comparison")
    parser.add_argument("--queries", type=str, help="Comma-separated query IDs (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="Run query 1 only")
    parser.add_argument("--no-score", action="store_true", help="Skip judge scoring")
    parser.add_argument("--score-only", action="store_true", help="Re-score existing results")
    args = parser.parse_args()
    
    RESULTS_DIR.mkdir(exist_ok=True)
    
    if args.score_only:
        # Load existing results and re-score
        if RESULTS_FILE.exists():
            with open(RESULTS_FILE) as f:
                existing = json.load(f)
            generate_summary(existing)
        else:
            print("No existing results found.")
    elif args.dry_run:
        run_comparison(query_ids=[1], score=not args.no_score)
    elif args.queries:
        ids = [int(x.strip()) for x in args.queries.split(",")]
        run_comparison(query_ids=ids, score=not args.no_score)
    else:
        run_comparison(score=not args.no_score)

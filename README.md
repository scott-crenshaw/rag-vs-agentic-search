# RAG vs. Agentic Search: A Cost/Benefit Analysis

Boris Cherny, the creator of Claude Code, [said something](https://x.com/bcherny/status/2017824286489383315) that got a lot of people's attention: "Early versions of Claude Code used RAG + a local vector db, but we found pretty quickly that agentic search generally works better." Nicolas Bustamante, who spent two years building AI agents for professional investors at [Fintool](https://x.com/nicbstme/status/2015174818497437834), went further — he wrote what he called "the RAG obituary."

Which tool is optimal to use when? Is RAG really dead, especially for those without unlimited token budgets?

## TL;DR

Neither approach is universally better. I ran the same 20 queries against both systems on two different corpora and the winner flipped depending on the corpus. Here's when to use each:

**Use RAG when** your corpus is well-structured and information-dense — curated knowledge bases, edited documentation, synthesized research. RAG is also better when queries require reasoning across multiple documents simultaneously, and when your corpus has enough overlapping coverage that imprecise retrieval still hits something useful.

**Use agentic search when** your corpus is heterogeneous and messy — raw source documents, mixed formats, varying quality. Also when you need access to structured data sources (databases, APIs) alongside documents, or when queries require iterative refinement where the model's judgment about relevance outperforms similarity scoring.

**Use both when** you have a mix of query types. Synthesis queries favor RAG's simultaneous context. Quantitative queries with structured data favor agentic search. A hybrid system that routes by query type would outperform either approach alone.

The rest of this piece shows how I got there.

## The Test

Two retrieval systems, both using Claude Sonnet as the generation model.

**The RAG system** is straightforward: TF-IDF vectorization over the document corpus, top-5 cosine similarity retrieval, retrieved chunks sent to Claude with an instruction to answer based on the provided context.

**The agentic search system** gives Claude six tools: list the corpus, search by metadata, keyword search, read a specific document, read a table, and query an EIA energy database. The agent decides its own retrieval strategy — which tools to use, in what order, and when to stop searching and start answering. Up to 12 rounds of tool use.

Same 20 test queries. Same Claude-as-judge scoring on three dimensions: accuracy, completeness, and precision. Same model. The only variable is how the system finds information before generating an answer.

I ran this experiment twice, against two different corpora. That's where it gets interesting.

## Run 1: The Synthesized Corpus

The first corpus was five well-structured domain research papers about the US energy market — roughly 50,000 words of carefully written, information-dense markdown. Each paper synthesized dozens of primary sources into coherent analysis. Think of it as the kind of knowledge base you'd get if you hired a domain expert to write internal research documents.

I chunked these at section level, added metadata, and built both retrieval systems against the same 115 documents.

**RAG won 11-6.**

| Category | RAG | Agentic | Tie |
|----------|-----|---------|-----|
| Simple factual | 1 | 1 | 2 |
| Table lookup | 2 | 1 | 0 |
| Cross-domain | 2 | 1 | 0 |
| Quantitative | 1 | 3 | 0 |
| Synthesis | 5 | 0 | 1 |

This was not what I expected. I'd set up the experiment to validate Cherny's claim, and the data said otherwise.

But when I looked at why RAG won, the explanation wasn't "RAG is better at retrieval." RAG's retrieval was often mediocre — for a question about US electricity generation, TF-IDF's top result was a demand forecasts document, not the generation mix document. But it didn't matter, because the corpus was so information-dense that even a wrong document often contained useful context. Claude compensated for imprecise retrieval by finding relevant information in whatever chunks it received.

RAG's real advantage was structural: it gives the model all its context in one shot. Five chunks, simultaneously visible, reason across them. The agentic system reads documents sequentially over multiple rounds. By the time it reads document three, the context from document one is diluted by tool call overhead.

This showed up most dramatically in synthesis queries, where RAG went 5-0. Questions like "what are the key supply chain bottlenecks across technologies" require holding multiple documents in mind at once. Sequential access can't match simultaneous context for that kind of reasoning.

The one category where agentic search won convincingly was quantitative queries (3-1). These required access to an EIA database with state-level generation statistics — structured data that RAG literally cannot embed. The agent called `query_eia_data` and got exact numbers. RAG couldn't even attempt it.

**Cost: RAG $0.43, Agentic $1.37.** The agentic system used 3.6x more input tokens, mostly on tool call overhead.

## Run 2: The Raw Corpus

If corpus quality explained RAG's advantage, then degrading the corpus should change the result. So I built a second corpus from the actual primary sources those research papers cited — raw government reports, industry analyses, news articles, and academic papers. 43 sources fetched as-is, no synthesis, no cleanup. Inconsistent formatting, HTML artifacts, varying quality. The kind of messy, heterogeneous document collection that exists in real organizations before anyone curates it.

Same 20 queries. Same scoring. Same models.

**Agentic search won 12-5.**

| Category | RAG | Agentic | Tie | Excluded |
|----------|-----|---------|-----|----------|
| Simple factual | 1 | 3 | 0 | 0 |
| Table lookup | 1 | 1 | 1 | 0 |
| Cross-domain | 0 | 2 | 1 | 0 |
| Quantitative | 0 | 4 | 0 | 0 |
| Synthesis | 3 | 2 | 0 | 1 |

The result flipped. Same queries, different corpus, opposite winner.

## What Changed

**RAG's retrieval fell apart.** On the synthesized corpus, TF-IDF found relevant chunks because information was dense and overlapping — multiple documents covered similar ground, so even imprecise retrieval hit something useful. On the raw corpus, similarity scores dropped to 0.06-0.14 (vs. 0.10-0.23 on the synthesized corpus). For a question about US electricity generation, RAG's top result was an article about MOF coatings. RAG admitted it couldn't find the answer on 13 of 20 queries.

**The agentic system's iteration paid off.** On simple factual queries, the agent could search, evaluate, and try again. For that same electricity generation question, it found the Ember US Electricity 2025 report and pulled the right numbers. This category flipped from 1-1-2 (Phase 1) to 3-1 (Phase 2). The agent's ability to judge its own results and refine its approach — the thing Cherny was talking about — matters most when retrieval quality is poor.

**Quantitative queries went 4-0 for agentic.** With the EIA database accessible, the agent answered questions like "How has coal generation changed in Texas from 2010 to 2024?" with precise data: 150.2 TWh in 2010, 65.5 TWh in 2024, a 56% decline. RAG can't query a database.

**Synthesis remained RAG's territory, but the gap narrowed.** Phase 1: 5-0 RAG. Phase 2: 3-2 RAG. The agent did better on synthesis when it couldn't rely on pre-synthesized material — it had to find and connect raw sources, which is closer to what agentic search is designed to do. But the hardest synthesis question (Q20: supply chain bottlenecks across technologies) still broke the agent — it burned all 12 tool rounds searching without ever producing an answer. Synthesis still favors simultaneous context over sequential access.

## The Cross-Phase Comparison

Here's the table that tells the whole story.

**Phase 1 — Synthesized Corpus (curated, information-dense)**

| Category | RAG | Agentic | Tie |
|----------|-----|---------|-----|
| Simple factual | 1 | 1 | 2 |
| Table lookup | 2 | 1 | 0 |
| Cross-domain | 2 | 1 | 0 |
| Quantitative | 1 | 3 | 0 |
| Synthesis | 5 | 0 | 1 |
| **Total** | **11** | **6** | **3** |

**Phase 2 — Raw Corpus (messy, heterogeneous, un-synthesized)**

| Category | RAG | Agentic | Tie |
|----------|-----|---------|-----|
| Simple factual | 1 | 3 | 0 |
| Table lookup | 1 | 1 | 1 |
| Cross-domain | 0 | 2 | 1 |
| Quantitative | 0 | 4 | 0 |
| Synthesis | 3 | 2 | 0* |
| **Total** | **5** | **12** | **2** |

*One synthesis query excluded — the agentic system answered from training data without using any tools, which doesn't test agentic search.

## The Cost Question

Agentic search costs more. Always. The question is whether it costs more per correct answer.

|  | Phase 1 | Phase 2 |
|--|---------|---------|
| RAG total cost | $0.43 | $0.40 |
| Agentic total cost | $1.37 | $1.16 |
| Ratio | 3.2x | 2.9x |

But the ratio varies dramatically by query type:

| Category | Phase 2 Token Ratio |
|----------|-------------------|
| Quantitative | 1.2x |
| Simple factual | 1.8x |
| Table lookup | 3.0x |
| Cross-domain | 3.4x |
| Synthesis | 5.3x |

Quantitative queries are agentic search at its most efficient — 1-2 tool calls to a structured database, correct answer, done. Synthesis is agentic search at its most expensive — 6-12 tool calls navigating documents, and sometimes it still fails.

The cost-per-correct-answer math favors agentic search when it wins quickly (quantitative, simple factual on messy corpora) and favors RAG when the corpus is clean enough for one-shot retrieval to work.

## What This Doesn't Cover

This is 20 queries across one domain with TF-IDF retrieval. It's enough to show that corpus characteristics matter, but there are things I didn't test.

I used TF-IDF, not embeddings. A vector-embedding RAG system with a model like `all-MiniLM-L6-v2` or Voyage would likely retrieve better chunks than TF-IDF, especially on the raw corpus where terminology varies across sources. That might narrow the gap in Phase 2, but I doubt it would close it — the fundamental problem on the raw corpus wasn't retrieval algorithm quality, it was information sparsity. Even perfect retrieval can't find an answer that's spread across three documents and needs to be synthesized.

I also didn't test at scale. 70 documents is small. At 10,000 or 100,000 documents, the dynamics may shift again — agentic search might struggle to navigate a huge corpus efficiently, while RAG's pre-computed index scales naturally. Or agentic search might benefit from better metadata filtering at scale. I don't know, and I won't speculate.

The scoring used Claude-as-judge, which has its own biases. A human evaluation might produce different results on individual queries, though the directional findings would likely hold.

## The Takeaway

Cherny and Bustamante aren't wrong. For the kind of corpora they work with — large, heterogeneous, constantly changing codebases and financial document streams — agentic search probably does work better. My Phase 2 results support that.

But "RAG is dead" is overstated. For well-structured, information-dense knowledge bases, RAG is cheaper, faster, and produces better results on the hardest queries. My Phase 1 results show that clearly.

The question isn't which approach is better. It's what your corpus looks like, what kinds of queries you need to answer, and what you can afford. Now you have data to make that decision.

---

*All code, data, and raw results are available in this repository. Built as part of an agent architecture curriculum exploring production AI patterns.*

— Scott Friedman
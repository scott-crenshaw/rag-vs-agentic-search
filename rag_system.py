"""
Module 5 — Traditional RAG System
===================================
Standard RAG pipeline: embed all corpus documents, retrieve by cosine similarity,
feed top-k chunks to Claude Sonnet for answer generation.

This is the baseline system. It can access narrative docs and table CSVs but has
NO access to the EIA queryable database (that's an agentic-only capability).

Architecture:
  1. Embed all narrative docs + table metadata using all-MiniLM-L6-v2
  2. On query: embed the query, find top-k most similar docs
  3. Send retrieved context + query to Claude Sonnet
  4. Return answer + metadata (tokens, latency, retrieved docs)
"""

import json
import time
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
import anthropic

# ── Configuration ──────────────────────────────────────────────────────
_base = Path(__file__).parent
CORPUS_DIR = _base / "corpus"
NARRATIVE_DIR = CORPUS_DIR / "narrative"
TABLES_DIR = CORPUS_DIR / "tables"
METADATA_DIR = CORPUS_DIR / "metadata"

MODEL = "claude-sonnet-4-20250514"
TOP_K = 5  # Number of chunks to retrieve


class RAGSystem:
    def __init__(self, top_k: int = TOP_K):
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),  # unigrams + bigrams for better matching
            sublinear_tf=True,   # log-normalize term frequencies
        )
        self.client = anthropic.Anthropic()
        self.docs = []         # list of {id, text, metadata}
        self.tfidf_matrix = None  # sparse matrix for similarity search
        
    def build_index(self):
        """Load all corpus documents, embed them, build the retrieval index."""
        print("Building RAG index...")
        
        # Load metadata index
        index_path = METADATA_DIR / "corpus_index.json"
        with open(index_path) as f:
            corpus_index = json.load(f)
        
        texts = []
        
        # ── Index narrative documents ──────────────────────────────────
        for doc_meta in corpus_index["documents"]:
            filepath = NARRATIVE_DIR / doc_meta["filename"]
            if not filepath.exists():
                continue
            
            content = filepath.read_text()
            # Strip YAML frontmatter for embedding (it's metadata, not content)
            if content.startswith("---"):
                end = content.find("---", 3)
                if end != -1:
                    content = content[end + 3:].strip()
            
            # Create embedding text: section title + first ~500 chars of content
            # (embedding the full doc would dilute the signal)
            embed_text = f"{doc_meta.get('section_title', '')}. {content[:800]}"
            
            self.docs.append({
                "id": doc_meta["doc_id"],
                "type": "narrative",
                "text": content,
                "embed_text": embed_text,
                "metadata": doc_meta,
            })
            texts.append(embed_text)
        
        # ── Index table CSVs ──────────────────────────────────────────
        for table_meta in corpus_index["tables"]:
            filepath = TABLES_DIR / table_meta["filename"]
            if not filepath.exists():
                continue
            
            csv_content = filepath.read_text()
            
            # Embedding text: caption + headers + first few rows
            embed_text = (
                f"Table: {table_meta.get('caption', 'untitled')}. "
                f"From {table_meta.get('section_title', '')} in domain {table_meta.get('domain', '')}. "
                f"Columns: {', '.join(table_meta.get('headers', []))}. "
                f"Data: {csv_content[:400]}"
            )
            
            self.docs.append({
                "id": f"table_{table_meta['table_id']}",
                "type": "table",
                "text": csv_content,
                "embed_text": embed_text,
                "metadata": table_meta,
            })
            texts.append(embed_text)
        
        # ── Build TF-IDF index ─────────────────────────────────────────
        print(f"  Building TF-IDF index over {len(texts)} documents...")
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        print(f"  Index built: {len(self.docs)} docs, {self.tfidf_matrix.shape[1]} features")
    
    def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """Retrieve top-k most relevant documents for a query."""
        if top_k is None:
            top_k = self.top_k
        
        query_vec = self.vectorizer.transform([query])
        similarities = sklearn_cosine(query_vec, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            doc = self.docs[idx]
            results.append({
                "doc_id": doc["id"],
                "type": doc["type"],
                "similarity": float(similarities[idx]),
                "text": doc["text"],
                "metadata": doc["metadata"],
            })
        
        return results
    
    def answer(self, query: str) -> dict:
        """Full RAG pipeline: retrieve → generate answer."""
        start_time = time.time()
        
        # Retrieve
        retrieved = self.retrieve(query)
        retrieval_time = time.time() - start_time
        
        # Build context from retrieved docs
        context_parts = []
        for i, doc in enumerate(retrieved):
            meta = doc["metadata"]
            if doc["type"] == "narrative":
                header = f"[Document {i+1}: {meta.get('domain_title', '')} — {meta.get('section_title', '')}]"
            else:
                header = f"[Table {i+1}: {meta.get('caption', 'untitled')} from {meta.get('section_title', '')}]"
            context_parts.append(f"{header}\n{doc['text']}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Generate answer
        system_prompt = (
            "You are a US energy market analyst. Answer the user's question based ONLY on "
            "the provided context documents. If the context doesn't contain enough information "
            "to answer fully, say what you can answer and note what's missing. "
            "Cite specific numbers and sources from the context. Be precise and concise."
        )
        
        user_message = f"""Context documents retrieved for your query:

{context}

---

Question: {query}

Answer based on the context above:"""
        
        gen_start = time.time()
        response = self.client.messages.create(
            model=MODEL,
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        gen_time = time.time() - gen_start
        
        answer_text = response.content[0].text
        
        return {
            "system": "rag",
            "query": query,
            "answer": answer_text,
            "retrieved_docs": [
                {
                    "doc_id": d["doc_id"],
                    "type": d["type"],
                    "similarity": d["similarity"],
                    "domain": d["metadata"].get("domain", ""),
                    "section_title": d["metadata"].get("section_title", ""),
                }
                for d in retrieved
            ],
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "retrieval_time_s": round(retrieval_time, 3),
            "generation_time_s": round(gen_time, 3),
            "total_time_s": round(time.time() - start_time, 3),
        }


def main():
    """Test the RAG system with a sample query."""
    rag = RAGSystem()
    rag.build_index()
    
    # Quick test
    query = "How much electricity did the US generate in 2024?"
    print(f"\nTest query: {query}")
    print("-" * 40)
    
    result = rag.answer(query)
    print(f"Answer: {result['answer'][:300]}...")
    print(f"\nRetrieved {len(result['retrieved_docs'])} docs:")
    for d in result['retrieved_docs']:
        print(f"  [{d['type']}] {d['domain']} — {d['section_title']} (sim: {d['similarity']:.3f})")
    print(f"\nTokens: {result['input_tokens']} in / {result['output_tokens']} out")
    print(f"Time: {result['total_time_s']}s (retrieval: {result['retrieval_time_s']}s, gen: {result['generation_time_s']}s)")


if __name__ == "__main__":
    main()

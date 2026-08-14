#!/usr/bin/env python3
"""Use case: upgrade an existing RAG stack by injecting mid-thought.

Standard RAG prepends retrieved context to the prompt *once*. The paper's
ablation shows that is ~neutral on reasoning tasks; injecting the *same*
retrieved content *inside the thinking trace* is what helps. You don't need a
new index --- wrap whatever retriever you already have (pgvector, Pinecone,
Elasticsearch, LlamaIndex, a plain list) in the tiny `Retriever` protocol:

    retrieve(question, interim_answer="", k=1, exclude_ids=frozenset()) -> list[Example]

    pip install "thinkretrieve"   # (no faiss needed if you bring your own store)
"""
from __future__ import annotations

from thinkretrieve import ThinkRetrieve, OpenAICompatBackend
from thinkretrieve.types import Example


class MyVectorStore:
    """Adapter around an existing corpus / vector DB.

    Replace the body of `search` with a call to your real store. The only
    contract ThinkRetrieve needs is: given the question (and the model's current
    interim answer), return up to k solved examples not already used.
    """

    def __init__(self, corpus: list[dict]):
        self.corpus = corpus  # each: {"id","question","solution", ...}

    def search(self, query: str, k: int):
        # DEMO stand-in: trivial keyword overlap. Swap for your DB's ANN search,
        # e.g. self.collection.query(query_texts=[query], n_results=k) for Chroma,
        # or index.query(vector=embed(query), top_k=k) for Pinecone.
        toks = set(query.lower().split())
        scored = sorted(self.corpus,
                        key=lambda r: len(toks & set(r["question"].lower().split())),
                        reverse=True)
        return scored[:k]

    # ---- the ThinkRetrieve Retriever protocol -------------------------
    def retrieve(self, question, interim_answer="", k=1, exclude_ids=frozenset()):
        hits = self.search(f"{question} {interim_answer}", k + len(exclude_ids))
        out = []
        for h in hits:
            if h["id"] in exclude_ids:
                continue
            out.append(Example(id=h["id"], question=h["question"], solution=h["solution"]))
            if len(out) >= k:
                break
        return out


if __name__ == "__main__":
    corpus = [
        {"id": 0, "question": "A shirt is 30% off $50. Final price?",
         "solution": "0.30*50=15; 50-15=35. Answer: $35"},
        {"id": 1, "question": "Increase 40 by 25%.",
         "solution": "40*1.25=50. Answer: 50"},
        {"id": 2, "question": "What percent of 200 is 30?",
         "solution": "30/200=0.15=15%. Answer: 15%"},
    ]
    retriever = MyVectorStore(corpus)
    backend = OpenAICompatBackend(model="qwen3:4b",
                                  base_url="http://localhost:11434/v1")

    tr = ThinkRetrieve(backend, retriever)
    result = tr.run("A laptop is discounted 20% to $640. What was the original price?")
    print(result.answer)

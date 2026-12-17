"""LESSON 9 - RERANK.   Code: rag/advanced.py, rerank()

Retrieval in two stages. Stage 1 is fast and rough: 20 candidates out of everything.
Stage 2 is slow and precise: a cross-encoder reads question and chunk together.
  bi-encoder    (lesson 3)  vectors made separately, chunk vectors can be stored in advance
  cross-encoder (here)      must run for every question-chunk pair, nothing can be stored

TRY IT
  1. In the app, switch on "Rerank results" and compare the sources.
  2. Add reranking to lesson 8 as a fourth method. Does hit@1 improve?

INTERVIEW: "Why not use the cross-encoder for everything?"
"""
import time

from _setup import load_samples, title

from rag import advanced, search

documents = load_samples()
question = "How long before I leave must I tell the company?"
candidates = search.search(question, documents, top_k=20)
started = time.perf_counter()
best = advanced.rerank(question, candidates, top_k=len(candidates))
seconds = time.perf_counter() - started

before = {h.chunk_id: rank for rank, h in enumerate(candidates, start=1)}
title(question)
print("new  old  score")
for rank, hit in enumerate(best[:6], start=1):
    print(f"{rank:>3}  {before[hit.chunk_id]:>3}  {hit.rerank_score:>6.2f}  {hit.name}: {hit.text[:60]!r}")
print(f"Reranking {len(candidates)} chunks took {seconds:.2f} s (the first run includes loading the model)")

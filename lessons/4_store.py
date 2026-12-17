"""LESSON 4 - STORE.   Code: rag/store.py and rag/pipeline.py (PART 1)

Embedding is slow, so we do it once per file and keep the result.
A vector store is a table with a vector column. There is no magic inside.

TRY IT
  1. Open data/lessons/library.db with "DB Browser for SQLite" and look at the tables.
  2. Run this lesson twice. Why is the second run much faster? (Hint: sha256 in pipeline.py)

CHECK YOURSELF: the text is stored next to the vector. Why isn't the vector enough?
"""
from _setup import load_samples, title

from rag import store

load_samples()
title("Documents")
for doc in store.list_documents():
    print(f"{doc['id']:>3}  {doc['kind']:<12} {doc['n_chunks']:>3} chunks  {doc['name']}")

title("Vectors")
ids, matrix = store.load_vectors([d["id"] for d in store.list_documents()])
print(f"One matrix of {matrix.shape[0]} chunks x {matrix.shape[1]} numbers, {matrix.nbytes / 1024:.0f} KB")

"""LESSON 5 - RETRIEVE.   Code: rag/search.py

This step decides the quality of your RAG. If the right chunk isn't found, even the best
model can't answer. So compare three methods on the same questions.

TRY IT
  1. Add questions about your own files.
  2. Find one question where keyword search wins, and one where meaning search wins.
  3. In rag/config.py set TOP_K = 1, then 15. What gets better? What gets worse?

CHECK YOURSELF: why does hybrid search merge the RANKS and not the scores?
"""
from _setup import load_samples, title

from rag import search

documents = load_samples()
questions = [
    "How many holidays do I get?",          # the handbook never says "holidays"
    "What is invoice INV-2044 for?",        # an exact code
    "Can I work from home?",
]
for question in questions:
    title(question)
    for mode in ("meaning", "keyword", "hybrid"):
        print(f"{mode}:")
        for hit in search.search(question, documents, mode, top_k=3):
            print(f"   {hit.name}, {hit.location}: {hit.text[:80]!r}")

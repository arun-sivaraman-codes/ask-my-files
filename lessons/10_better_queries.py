"""LESSON 10 - BETTER QUERIES.   Code: rag/advanced.py, multi_query() and hyde()   (needs an AI model)

People write short, vague questions. Documents use other words. Two ways to close the gap:
  multi-query  ask in several ways, then merge the results
  HyDE         let the model write a made-up answer, and search with that

TRY IT
  1. Use a question with slang, or in another language.
  2. Find a case where HyDE leads the search to the WRONG place. Why does that happen?

INTERVIEW: "What do these techniques cost?" (Hint: count the model calls and the waiting time.)
"""
import sys

from _setup import load_samples, title

from rag import advanced, llm, search

documents = load_samples()
question = " ".join(sys.argv[1:]) or "what happens if i am ill"


def show(hits):
    for hit in hits:
        print(f"   {hit.name}, {hit.location}: {hit.text[:70]!r}")


title(f"Normal search: {question}")
show(search.search(question, documents, top_k=3))
try:
    queries = advanced.multi_query(question)
    title("Multi-query")
    print("\n".join(queries))
    show(advanced.fuse([search.search(q, documents, top_k=10) for q in queries], top_k=3))

    passage = advanced.hyde(question)
    title("HyDE")
    print(passage)
    show(search.search(passage, documents, "meaning", top_k=3))
except llm.LLMError as e:
    print(e)

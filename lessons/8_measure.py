"""LESSON 8 - MEASURE.   The step most tutorials skip.

"It feels better" isn't enough. Write questions where you know which file holds the answer,
and count how often search finds it. Then change ONE setting and count again.

hit@k = in how many questions is the right file among the first k chunks?

TRY IT
  1. Add 10 questions about your own files. Include hard ones.
  2. Change CHUNK_SIZE in rag/config.py, delete data/lessons, and run again.
  3. Replace the embedding model in .env and compare.

CHECK YOURSELF: hit@6 is 100% but answers are still wrong. Where do you look next?
"""
from _setup import load_samples, title

from rag import search

QUESTIONS = [
    ("How many holidays do I get?", "employee_handbook.pdf"),
    ("Can I work from home?", "employee_handbook.pdf"),
    ("How much notice must I give when I quit?", "employee_handbook.pdf"),
    ("What is invoice INV-2044 for?", "invoice_scan.png"),
    ("Who supplied the office chairs?", "invoice_scan.png"),
    ("When does the mobile app launch?", "project_notes.docx"),
    ("What could delay the project?", "project_notes.docx"),
    ("Which laptop do we have in stock?", "stock.xlsx"),
    ("How much was sold in the South?", "sales_2026.csv"),
]
documents = load_samples()
title("Retrieval quality")
print(f"{'method':<10}{'hit@1':>8}{'hit@3':>8}{'hit@6':>8}")
for mode in ("meaning", "keyword", "hybrid"):
    found = [[h.name for h in search.search(q, documents, mode, top_k=6)] for q, _ in QUESTIONS]
    rates = [sum(answer in names[:k] for names, (_, answer) in zip(found, QUESTIONS)) / len(QUESTIONS)
             for k in (1, 3, 6)]
    print(f"{mode:<10}" + "".join(f"{r:>8.0%}" for r in rates))

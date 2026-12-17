"""LESSON 2 - CHUNK.   Code: rag/chunker.py

We cut text into pieces, because we want to give the model the one relevant paragraph
and not the whole file. Size is a trade-off:
  too small -> a chunk lacks context ("It is 18 days." What is?)
  too big   -> one vector has to stand for many topics, so it matches none of them well

TRY IT
  1. Change the sizes below to 80 and 2000. Read the chunks as if you were the model.
  2. Set overlap=0. Find a sentence that lost its meaning at a cut.

CHECK YOURSELF: which question could chunk 2 answer by itself, with nothing else to look at?
"""
from _setup import SAMPLES, title

from rag import chunker, readers

text = "\n\n".join(s.text for s in readers.read_file(SAMPLES / "employee_handbook.pdf").sections)
for size, overlap in [(200, 40), (600, 100)]:
    chunks = chunker.split_text(text, size, overlap)
    title(f"size {size}, overlap {overlap}: {len(chunks)} chunks")
    for number, chunk in enumerate(chunks[:4], start=1):
        print(f"--- {number} ({len(chunk)} characters)\n{chunk}")

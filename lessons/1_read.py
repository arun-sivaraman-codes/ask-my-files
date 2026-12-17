"""LESSON 1 - READ.   Code: rag/readers.py

A model can't search a PDF or a photo. First, everything must become text.
We keep the LOCATION of each piece, because later the answer must be able to say "page 2".

TRY IT
  1. Run this lesson on a file of your own:  python lessons/1_read.py path/to/file.pdf
  2. Compare the output with the real file. What got lost? Tables? Columns? Headers?
  3. Add a reader for a new type, such as .eml (Python has an "email" module).

CHECK YOURSELF: why does the scanned PDF need a different route than the normal one?
"""
import sys
from pathlib import Path

from _setup import SAMPLES, title

from rag import readers

files = [Path(a) for a in sys.argv[1:]] or sorted(p for p in SAMPLES.iterdir() if p.is_file())
for path in files:
    title(path.name)
    parsed = readers.read_file(path)
    for section in parsed.sections:
        print(f"[{section.location}] {section.text[:250]!r}")
    for sheet, table in parsed.tables.items():
        print(f"[sheet {sheet}] {len(table)} rows\n{table.head(3)}")
    for note in parsed.notes:
        print("NOTE:", note)

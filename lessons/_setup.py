"""Shared by the lessons: finds the project, and keeps lesson data apart from the app's data."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = str(ROOT / "data" / "lessons")


def title(text):
    print(f"\n=== {text} ===")


def load_samples():
    """Put all sample files in the lesson library (only the first time). Returns their ids."""
    from rag import pipeline
    return [pipeline.ingest(p.name, p.read_bytes())[0] for p in sorted(SAMPLES.iterdir()) if p.is_file()]

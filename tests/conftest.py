"""Tests run offline: a fake embedding model and a fake AI model, in a temporary data folder."""
import os
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["LLM_PROVIDER"] = "none"

from rag import embedder  # noqa: E402


class WordCountModel:
    """Similar words give similar vectors. Enough to test the plumbing, not the quality."""
    def passage_embed(self, texts):
        for text in texts:
            vector = np.zeros(256)
            for word in text.lower().split():
                vector[zlib.crc32(word.strip(".,:;?").encode()) % 256] += 1
            yield vector

    def query_embed(self, text):
        return self.passage_embed([text])


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(embedder, "_model", lambda: WordCountModel())


@pytest.fixture(autouse=True, scope="session")
def remember_ocr():
    """OCR is slow. Read each sample picture only once per test run."""
    from rag import readers
    real, seen = readers.ocr, {}

    def ocr(image):
        key = hash(image.tobytes())
        if key not in seen:
            seen[key] = real(image)
        return seen[key]
    readers.ocr = ocr


@pytest.fixture
def library():
    """All sample files, freshly added. Removed again after the test."""
    from rag import pipeline, store
    files = sorted((ROOT / "samples").iterdir())
    ids = {p.name: pipeline.ingest(p.name, p.read_bytes())[0] for p in files}
    yield ids
    for doc in store.list_documents():
        pipeline.delete(doc["id"])

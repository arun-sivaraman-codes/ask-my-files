"""STEP 3 - EMBED: turn text into a vector, so that similar meanings get similar vectors.

The model runs on your computer. It is downloaded once, on first use.
"""
from functools import lru_cache

import numpy as np

from . import config


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    try:
        return TextEmbedding(config.EMBED_MODEL)
    except Exception as e:
        raise RuntimeError(
            f"The embedding model {config.EMBED_MODEL} couldn't be loaded. "
            f"The first use needs an internet connection to download it. ({e})"
        ) from e


def _normalise(vectors) -> np.ndarray:
    """Make every vector length 1. Then a simple dot product equals cosine similarity."""
    matrix = np.asarray(list(vectors), dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def embed_chunks(texts: list[str]) -> np.ndarray:
    return _normalise(_model().passage_embed(texts))


def embed_question(question: str) -> np.ndarray:
    return _normalise(_model().query_embed(question))[0]

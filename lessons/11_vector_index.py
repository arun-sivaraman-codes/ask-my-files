"""LESSON 11 - VECTOR INDEX.   Code: rag/advanced.py, IVFIndex

Comparing with every vector is exact, but the time grows with the number of vectors.
Vector databases use an APPROXIMATE index: much faster, and it sometimes misses a neighbour.
  IVF   groups vectors into cells and looks in the nearest few (built here, in 25 lines)
  HNSW  a graph of neighbours that you walk towards the question (the usual default elsewhere)
recall@10 = how many of the true 10 nearest did the index find?

TRY IT
  1. Change n_cells to 50 and to 1000. What happens to speed and recall?
  2. Set spread = 3.0 (no clear groups). Why does recall drop?

INTERVIEW: "Search got faster but answers got worse after we moved to a vector database. Why?"
"""
import time

import numpy as np
from _setup import title

from rag.advanced import IVFIndex

# Random vectors in groups, because the vectors of real texts also form groups (topics).
N, DIMENSIONS, spread = 100_000, 128, 0.8
rng = np.random.default_rng(1)


def unit(m):
    return (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)


topics = unit(rng.normal(size=(300, DIMENSIONS)))
noise = spread / np.sqrt(DIMENSIONS)
vectors = unit(topics[rng.integers(300, size=N)] + rng.normal(size=(N, DIMENSIONS)) * noise)
queries = unit(topics[rng.integers(300, size=100)] + rng.normal(size=(100, DIMENSIONS)) * noise)

started = time.perf_counter()
exact = [(vectors @ q).argsort()[::-1][:10] for q in queries]
exact_ms = (time.perf_counter() - started) / len(queries) * 1000

started = time.perf_counter()
index = IVFIndex(vectors, n_cells=300)
title(f"{N:,} vectors, index built in {time.perf_counter() - started:.1f} s")
print(f"{'method':<22}{'ms per query':>14}{'recall@10':>12}")
print(f"{'exact':<22}{exact_ms:>14.2f}{1:>12.0%}")
for n_probe in (1, 3, 10, 30):
    started = time.perf_counter()
    found = [index.search(q, 10, n_probe) for q in queries]
    ms = (time.perf_counter() - started) / len(queries) * 1000
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, found)])
    print(f"{f'IVF, {n_probe} of 300 cells':<22}{ms:>14.2f}{recall:>12.0%}")

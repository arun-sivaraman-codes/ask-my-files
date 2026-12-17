"""STEP 5 - RETRIEVE: find the chunks most likely to answer the question.

Two methods with opposite strengths:
  meaning search  finds "annual leave" when you ask about "holidays", but is weak on codes and names
  keyword search  finds "INV-2044" exactly, but doesn't know synonyms
Hybrid search merges both rankings.
"""
import re
from dataclasses import dataclass

from . import config, embedder, store

STOPWORDS = set("a an and are as at be by can did do does for from had has have how i in is it its me my of on or "
                "our that the their there these this to was we were what when where which who why will with you "
                "your tell about please show give".split())


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    name: str
    location: str
    text: str
    score: float
    meaning_rank: int | None
    keyword_rank: int | None
    similarity: float | None
    rerank_score: float | None = None


def meaning_search(question: str, doc_ids) -> list[tuple[int, float]]:
    ids, matrix = store.load_vectors(doc_ids)
    if not ids:
        return []
    similarity = matrix @ embedder.embed_question(question)  # this one line is the "vector search"
    best = similarity.argsort()[::-1][:config.CANDIDATES]
    return [(ids[i], float(similarity[i])) for i in best]


def keyword_search(question: str, doc_ids) -> list[int]:
    words = [w for w in re.findall(r"\w+", question.lower()) if w not in STOPWORDS]
    if not words:
        return []
    return store.keyword_matches(" OR ".join(f'"{w}"' for w in words), doc_ids, config.CANDIDATES)


def search(question: str, doc_ids, mode: str = "hybrid", top_k: int | None = None) -> list[Hit]:
    doc_ids = list(doc_ids)
    if not doc_ids:
        return []
    by_meaning = meaning_search(question, doc_ids) if mode in ("hybrid", "meaning") else []
    by_keyword = keyword_search(question, doc_ids) if mode in ("hybrid", "keyword") else []

    # Reciprocal Rank Fusion. The two scores can't be compared, so we only use positions:
    # each list gives a chunk 1 / (60 + rank) points. High in both lists wins.
    similarity = dict(by_meaning)
    meaning_rank = {chunk_id: rank for rank, (chunk_id, _) in enumerate(by_meaning, start=1)}
    keyword_rank = {chunk_id: rank for rank, chunk_id in enumerate(by_keyword, start=1)}
    points = {
        chunk_id: sum(1 / (60 + ranks[chunk_id]) for ranks in (meaning_rank, keyword_rank) if chunk_id in ranks)
        for chunk_id in {*meaning_rank, *keyword_rank}
    }
    best = sorted(points, key=points.get, reverse=True)[:top_k or config.TOP_K]
    details = store.chunks_by_id(best)
    return [
        Hit(chunk_id=i, doc_id=details[i]["doc_id"], name=details[i]["name"], location=details[i]["location"],
            text=details[i]["text"], score=points[i], meaning_rank=meaning_rank.get(i),
            keyword_rank=keyword_rank.get(i), similarity=similarity.get(i))
        for i in best if i in details
    ]

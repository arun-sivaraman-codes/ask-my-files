"""STEP 4 - STORE: keep documents, chunks and vectors in one SQLite file.

A "vector database" is less mysterious than it sounds: it is a table with a vector column
plus a fast way to find the nearest ones. Here we compare with every vector, which is
fine up to roughly a hundred thousand chunks. Look at data/library.db with any SQLite viewer.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, path TEXT, sha256 TEXT UNIQUE,
    kind TEXT, size INTEGER, added_at TEXT, embed_model TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id INTEGER, location TEXT, text TEXT, vector BLOB);
CREATE INDEX IF NOT EXISTS chunks_by_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS sheets (table_name TEXT PRIMARY KEY, doc_id INTEGER, sheet TEXT, n_rows INTEGER);
"""


@contextmanager
def connect():
    db = sqlite3.connect(config.LIBRARY_DB, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:  # commits at the end, or undoes everything if something fails
            yield db
    finally:
        db.close()


def find_by_hash(sha256: str):
    with connect() as db:
        return db.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()


def add_document(name, sha256, size) -> int:
    with connect() as db:
        return db.execute(
            "INSERT INTO documents (name, sha256, size, added_at, notes) VALUES (?, ?, ?, ?, '[]')",
            (name, sha256, size, datetime.now().isoformat(timespec="seconds")),
        ).lastrowid


def save_index(doc_id, path, kind, notes, chunks, vectors, sheets):
    """Replace everything indexed for a document. chunks is a list of (location, text)."""
    with connect() as db:
        _clear(db, doc_id)
        db.execute("UPDATE documents SET path=?, kind=?, notes=?, embed_model=? WHERE id=?",
                   (str(path), kind, json.dumps(notes), config.EMBED_MODEL, doc_id))
        for (location, text), vector in zip(chunks, vectors, strict=True):
            chunk_id = db.execute("INSERT INTO chunks (doc_id, location, text, vector) VALUES (?, ?, ?, ?)",
                                  (doc_id, location, text, vector.tobytes())).lastrowid
            db.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (chunk_id, text))
        db.executemany("INSERT INTO sheets VALUES (?, ?, ?, ?)",
                       [(table, doc_id, sheet, n_rows) for table, sheet, n_rows in sheets])


def _clear(db, doc_id):
    db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)", (doc_id,))
    db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    db.execute("DELETE FROM sheets WHERE doc_id = ?", (doc_id,))


def delete_document(doc_id):
    with connect() as db:
        _clear(db, doc_id)
        db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def list_documents() -> list[dict]:
    with connect() as db:
        rows = db.execute("SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS n_chunks "
                          "FROM documents d ORDER BY d.id DESC").fetchall()
    return [{**row, "notes": json.loads(row["notes"])} for row in map(dict, rows)]


def get_chunks(doc_id) -> list[dict]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            "SELECT id, location, text FROM chunks WHERE doc_id = ? ORDER BY id", (doc_id,))]


def get_sheets(doc_ids) -> list[dict]:
    with connect() as db:
        return [dict(r) for r in db.execute(
            f"SELECT s.*, d.name FROM sheets s JOIN documents d ON d.id = s.doc_id "
            f"WHERE s.doc_id IN ({_marks(doc_ids)}) ORDER BY s.table_name", list(doc_ids))]


def load_vectors(doc_ids) -> tuple[list[int], np.ndarray]:
    with connect() as db:
        rows = db.execute(
            f"SELECT c.id, c.vector FROM chunks c JOIN documents d ON d.id = c.doc_id "
            f"WHERE d.embed_model = ? AND c.doc_id IN ({_marks(doc_ids)})",
            [config.EMBED_MODEL, *doc_ids]).fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)
    return [r["id"] for r in rows], np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])


def keyword_matches(fts_query, doc_ids, limit) -> list[int]:
    with connect() as db:
        return [r["id"] for r in db.execute(
            f"SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
            f"WHERE chunks_fts MATCH ? AND c.doc_id IN ({_marks(doc_ids)}) "
            f"ORDER BY bm25(chunks_fts) LIMIT ?", [fts_query, *doc_ids, limit])]


def chunks_by_id(ids) -> dict[int, dict]:
    with connect() as db:
        rows = db.execute(f"SELECT c.id, c.doc_id, c.location, c.text, d.name FROM chunks c "
                          f"JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({_marks(ids)})", list(ids))
        return {r["id"]: dict(r) for r in rows}


def _marks(values) -> str:
    return ",".join("?" * len(values))

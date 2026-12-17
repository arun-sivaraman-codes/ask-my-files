"""SPREADSHEETS: why they need more than RAG.

RAG hands the model a few chunks. "What are the total sales?" needs EVERY row, so plain RAG
would add up six chunks and give a confident wrong answer. Instead we load each sheet
into a database, let the model write SQL, and let the database do the arithmetic.
"""
import re
import sqlite3
import time
from contextlib import closing

import pandas as pd

from . import config, store

MAX_RESULT_ROWS = 50


def slug(text: str, fallback: str) -> str:
    name = re.sub(r"\W+", "_", str(text).strip().lower()).strip("_")[:40]
    return f"c_{name}" if name[:1].isdigit() else name or fallback


def clean(table: pd.DataFrame) -> pd.DataFrame:
    """Simple column names, and only values that SQLite can store."""
    table = table.dropna(how="all").copy()
    names, used = [], set()
    for i, column in enumerate(table.columns, start=1):
        base = name = slug(column, f"column_{i}")
        n = 2
        while name in used:
            name, n = f"{base}_{n}", n + 1
        used.add(name)
        names.append(name)
    table.columns = names
    for column in names:
        if pd.api.types.is_datetime64_any_dtype(table[column]):
            dates = table[column]
            whole_days = (dates.dropna() == dates.dropna().dt.normalize()).all()
            table[column] = dates.dt.strftime("%Y-%m-%d" if whole_days else "%Y-%m-%d %H:%M:%S")
        elif table[column].dtype == object:
            table[column] = table[column].map(
                lambda v: None if pd.isna(v) else v if isinstance(v, (int, float, str)) else str(v))
    return table


def as_text(table: pd.DataFrame, title: str) -> list[str]:
    """Rows as readable lines, so that search can find them too."""
    lines = [f"Table {title}. Columns: {', '.join(table.columns)}. Rows: {len(table)}."]
    for row in table.head(config.MAX_ROWS_AS_TEXT).to_dict("records"):
        lines.append("; ".join(f"{k}: {v}" for k, v in row.items() if pd.notna(v)))
    return lines


def save(doc_id: int, sheets: dict[str, pd.DataFrame]) -> list[tuple[str, str, int]]:
    drop(doc_id)
    saved = []
    with closing(sqlite3.connect(config.TABLES_DB, timeout=30)) as db, db:
        for number, (sheet, table) in enumerate(sheets.items(), start=1):
            name = f"t{doc_id}_{number}_{slug(sheet, 'sheet')}"
            table.to_sql(name, db, index=False)
            saved.append((name, sheet, len(table)))
    return saved


def drop(doc_id: int):
    with closing(sqlite3.connect(config.TABLES_DB, timeout=30)) as db, db:
        names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            if name.startswith(f"t{doc_id}_"):
                db.execute(f'DROP TABLE "{name}"')


def load(name: str, limit: int = 1000) -> pd.DataFrame:
    with closing(sqlite3.connect(config.TABLES_DB)) as db:
        return pd.read_sql_query(f'SELECT * FROM "{name}" LIMIT {int(limit)}', db)


def describe(doc_ids) -> str:
    """What the model needs to write correct SQL: names, types, example values and sample rows."""
    parts = []
    with closing(sqlite3.connect(config.TABLES_DB)) as db:
        for sheet in store.get_sheets(doc_ids):
            name = sheet["table_name"]
            lines = [f'TABLE {name}  (file: {sheet["name"]}, sheet: {sheet["sheet"]}, {sheet["n_rows"]} rows)']
            for _, column, kind, *_ in db.execute(f'PRAGMA table_info("{name}")').fetchall():
                values = [r[0] for r in db.execute(
                    f'SELECT DISTINCT "{column}" FROM "{name}" WHERE "{column}" IS NOT NULL LIMIT 13')]
                few = kind == "TEXT" and len(values) <= 12
                shown = ", ".join(repr(v)[:60] for v in (values if few else values[:3]))
                lines.append(f'  "{column}" {kind}  {"all values" if few else "examples"}: {shown}')
            last = db.execute(f'SELECT * FROM "{name}" ORDER BY rowid DESC LIMIT 1').fetchone()
            lines.append(f"  last row (check if it is a total): {last}")
            parts.append("\n".join(lines))
    return "\n\n".join(parts)


def run_sql(sql: str, allowed_tables: set[str]) -> pd.DataFrame:
    """Run SQL written by the model. Never trust it: read-only, chosen files only, and a time limit."""
    def check(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_READ:
            return sqlite3.SQLITE_OK if arg1 in allowed_tables or not arg1 else sqlite3.SQLITE_DENY
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if (arg2 or "").lower() == "load_extension" else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    with closing(sqlite3.connect(f"{config.TABLES_DB.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.set_authorizer(check)
        deadline = time.monotonic() + 5
        db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        cursor = db.execute(sql)
        rows = cursor.fetchmany(MAX_RESULT_ROWS)
        return pd.DataFrame(rows, columns=[c[0] for c in cursor.description])

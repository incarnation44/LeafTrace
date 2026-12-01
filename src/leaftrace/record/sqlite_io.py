"""SQLite WAL (user_version=2) storage for 32-column LeafTrace results."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path

from leaftrace.constants import COLS, SCHEMA_VERSION
from leaftrace.record.schema import FLOAT_COLS, INT_COLS, validate_record


def _sql_type(col: str) -> str:
    if col in INT_COLS:
        return "INTEGER"
    if col in FLOAT_COLS:
        return "REAL"
    return "TEXT"


def init_db(db_path: str | Path) -> None:
    """Initialize SQLite WAL database with user_version=2 and the 32-column results table."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    col_defs = ", ".join(
        f"{col} TEXT PRIMARY KEY" if col == "result_id" else f"{col} {_sql_type(col)}"
        for col in COLS
    )
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.execute(f"CREATE TABLE IF NOT EXISTS results ({col_defs})")
        conn.commit()


def insert_results(db_path: str | Path, rows: Iterable[Mapping[str, object]]) -> int:
    """Validate and upsert analysis records into SQLite."""
    validated = [validate_record(row) for row in rows]
    if not validated:
        init_db(db_path)
        return 0
    init_db(db_path)
    placeholders = ", ".join("?" for _ in COLS)
    col_list = ", ".join(COLS)
    sql = f"INSERT OR REPLACE INTO results ({col_list}) VALUES ({placeholders})"
    values = [tuple(rec[col] for col in COLS) for rec in validated]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(sql, values)
        conn.commit()
    return len(validated)


def fetch_results(db_path: str | Path) -> list[dict[str, object]]:
    """Read all 32-column rows from SQLite in insertion/result order."""
    col_list = ", ".join(COLS)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(f"SELECT {col_list} FROM results ORDER BY rowid")
        return [
            {col: raw[idx] for idx, col in enumerate(COLS)}
            for raw in cursor.fetchall()
        ]

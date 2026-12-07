"""SQLite WAL (user_version=2) storage for 32-column LeafTrace results."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path

from leaftrace.constants import COLS, SCHEMA_VERSION
from leaftrace.record.schema import FLOAT_COLS, INT_COLS, validate_record

_SQLITE_TIMEOUT_SEC = 30.0
_BUSY_TIMEOUT_MS = 30000


def _sql_type(col: str) -> str:
    if col in INT_COLS:
        return "INTEGER"
    if col in FLOAT_COLS:
        return "REAL"
    return "TEXT"


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=_SQLITE_TIMEOUT_SEC)
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    mode_row = conn.execute("PRAGMA journal_mode").fetchone()
    if mode_row is None or str(mode_row[0]).lower() != "wal":
        conn.execute("PRAGMA journal_mode=WAL")
    ver_row = conn.execute("PRAGMA user_version").fetchone()
    existing_ver = int(ver_row[0]) if ver_row else 0
    if existing_ver not in (0, SCHEMA_VERSION):
        raise ValueError(
            f"Incompatible SQLite schema user_version={existing_ver}; expected {SCHEMA_VERSION}"
        )
    if existing_ver != SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    col_defs = ", ".join(
        f"{col} TEXT PRIMARY KEY" if col == "result_id" else f"{col} {_sql_type(col)}"
        for col in COLS
    )
    conn.execute(f"CREATE TABLE IF NOT EXISTS results ({col_defs})")


def init_db(db_path: str | Path) -> None:
    """Initialize SQLite WAL database with user_version=2 and the 32-column results table."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as conn, conn:
        _ensure_schema(conn)


def insert_results(db_path: str | Path, rows: Iterable[Mapping[str, object]]) -> int:
    """Validate and upsert analysis records into SQLite."""
    validated = [validate_record(row) for row in rows]
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    placeholders = ", ".join("?" for _ in COLS)
    col_list = ", ".join(COLS)
    sql = f"INSERT OR REPLACE INTO results ({col_list}) VALUES ({placeholders})"
    values = [tuple(rec[col] for col in COLS) for rec in validated]
    with closing(_connect(path)) as conn, conn:
        _ensure_schema(conn)
        if values:
            conn.executemany(sql, values)
    return len(validated)


def fetch_results(db_path: str | Path) -> list[dict[str, object]]:
    """Read all 32-column rows from SQLite in insertion/result order."""
    col_list = ", ".join(COLS)
    with closing(_connect(db_path)) as conn:
        cursor = conn.execute(f"SELECT {col_list} FROM results ORDER BY rowid")
        return [
            {col: raw[idx] for idx, col in enumerate(COLS)}
            for raw in cursor.fetchall()
        ]

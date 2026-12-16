"""UTF-8 BOM-free CSV serialization and lossless typed deserialization."""
from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path

from leaftrace.constants import COLS
from leaftrace.record.schema import (
    FLOAT_COLS,
    INT_COLS,
    NULLABLE_STR_COLS,
    validate_record,
)

_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _encode_cell(val: object, spreadsheet_safe: bool) -> str:
    if val is None:
        return ""
    text = str(val)
    if spreadsheet_safe and text.startswith(_FORMULA_PREFIXES):
        return f"'{text}"
    return text


def _decode_cell(col: str, raw: str) -> object:
    if col in INT_COLS:
        return None if raw == "" else int(raw)
    if col in FLOAT_COLS:
        return None if raw == "" else float(raw)
    if col in NULLABLE_STR_COLS:
        return None if raw == "" else raw
    return raw


def write_csv(
    csv_path: str | Path,
    rows: Iterable[Mapping[str, object]],
    *,
    spreadsheet_safe: bool = True,
) -> int:
    """Validate and write 32-column records to a BOM-free UTF-8 CSV file.

    ``spreadsheet_safe`` defaults to True so cells beginning with =, +, - or @ are
    neutralised with a leading apostrophe unless the caller explicitly opts out.
    """
    validated = [validate_record(row) for row in rows]
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(COLS)
        for rec in validated:
            writer.writerow([_encode_cell(rec[col], spreadsheet_safe) for col in COLS])
    return len(validated)


def read_csv(csv_path: str | Path) -> list[dict[str, object]]:
    """Read a 32-column CSV back into typed Python dictionaries."""
    with Path(csv_path).open("r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames != list(COLS):
            raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")
        return [
            {col: _decode_cell(col, raw_row[col]) for col in COLS}
            for raw_row in reader
        ]

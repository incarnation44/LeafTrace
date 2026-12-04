"""Tests for 32-column schema guards, SQLite/CSV round-trip, CLI analyze, and core isolation."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from leaftrace.constants import COLS, SCHEMA_VERSION
from leaftrace.core import analyze_image, analyze_rgb_array, load_profile
from leaftrace.record import (
    fetch_results,
    insert_results,
    read_csv,
    validate_record,
    write_csv,
)


def test_record_sqlite_csv_roundtrip_and_guards(tmp_path: Path) -> None:
    """Verify lossless 32-col SQLite WAL <-> BOM-free CSV round-trip and safety guards."""
    profile = load_profile()
    solid = np.full((128, 128, 3), (205, 205, 200), dtype=np.uint8)
    no_leaf_res = analyze_rgb_array(solid, profile, file_path="sample/empty.png", run_id="r1")

    leaf_img = solid.copy()
    yy, xx = np.ogrid[:128, :128]
    leaf_mask = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 38**2
    leaf_img[leaf_mask] = (90, 125, 65)
    leaf_img[leaf_mask & (((xx - 64) ** 2 + (yy - 64) ** 2) <= 10**2)] = (145, 88, 42)
    ok_res = analyze_rgb_array(leaf_img, profile, file_path="sample/leaf.png", run_id="r1")

    rows = [no_leaf_res.to_record_dict(), ok_res.to_record_dict()]
    db_path = tmp_path / "results.db"
    csv_path = tmp_path / "results.csv"

    assert insert_results(db_path, rows) == 2
    assert write_csv(csv_path, rows) == 2
    assert not csv_path.read_bytes().startswith(b"\xef\xbb\xbf")

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (SCHEMA_VERSION,)
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)

    db_rows = fetch_results(db_path)
    csv_rows = read_csv(csv_path)
    assert len(db_rows) == 2
    assert db_rows == csv_rows
    assert list(db_rows[0].keys()) == list(COLS)
    assert db_rows[0]["status"] == "no_leaf"
    assert db_rows[0]["ratio_pct"] is None
    assert db_rows[0]["grade"] is None

    formula_row = dict(rows[1])
    formula_row["sample_id"] = "=CMD|calc"
    safe_csv = tmp_path / "safe.csv"
    write_csv(safe_csv, [formula_row], spreadsheet_safe=True)
    safe_back = read_csv(safe_csv)
    assert safe_back[0]["sample_id"] == "'=CMD|calc"

    bad_scale = dict(rows[1])
    bad_scale["px_per_cm"] = 10.0
    with pytest.raises(ValueError, match="px_per_cm"):
        validate_record(bad_scale)

    bad_abs = dict(rows[1])
    bad_abs["file_path"] = "C:/secret/leaf.png"
    with pytest.raises(ValueError, match="absolute"):
        validate_record(bad_abs)


def test_cli_analyze_and_unicode_path(tmp_path: Path) -> None:
    """Verify CLI analyze command handles Unicode paths, emits clean JSON, and writes CSV/DB."""
    img_path = tmp_path / "한글_잎사진.png"
    rgb = np.full((128, 128, 3), (205, 205, 200), dtype=np.uint8)
    yy, xx = np.ogrid[:128, :128]
    leaf = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 36**2
    rgb[leaf] = (62, 138, 52)
    Image.fromarray(rgb).save(img_path)

    out_csv = tmp_path / "cli_out.csv"
    out_db = tmp_path / "cli_out.db"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "leaftrace.cli.main",
            "analyze",
            str(img_path),
            "--out-csv",
            str(out_csv),
            "--out-db",
            str(out_db),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["count"] == 1
    assert payload["results"][0]["file_path"] == "한글_잎사진.png"
    assert out_csv.is_file()
    assert out_db.is_file()

    err_res = analyze_image(b"not-an-image", display_path="bad.jpg")
    assert err_res.status == "error"
    assert err_res.error_code == "ERR_DECODE_FAILED"


def test_pipeline_import_isolation() -> None:
    """Verify leaftrace.core.pipeline never imports GUI, ONNX, SQLite, or record modules."""
    code = (
        "import sys, leaftrace.core.pipeline; "
        "forbidden = [m for m in ('PySide6', 'onnxruntime', 'sqlite3', 'leaftrace.record') "
        "if m in sys.modules]; "
        "assert not forbidden, f'Forbidden imports: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

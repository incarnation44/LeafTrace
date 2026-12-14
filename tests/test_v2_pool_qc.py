"""v2 pool QC filter: keep labelled classes, drop retake photos."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "v2" / "pool_qc_filter.py"


def _load():
    spec = importlib.util.spec_from_file_location("v2_pool_qc", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_decide():
    m = _load()
    assert m.decide("Tomato___Leaf_Mold", "ok", ()) == "no_label_definition"
    assert m.decide("Tomato___Bacterial_spot", "ok", ("BLUR", "GRADE_AMBIG")) == "keep"
    assert (
        m.decide("Tomato___Bacterial_spot", "ok", ("LEAF_TOUCHES_BORDER",))
        == "LEAF_TOUCHES_BORDER"
    )
    assert m.decide("Tomato___healthy", "ok", ("MULTI_LEAF",)) == "MULTI_LEAF"
    assert m.decide("Tomato___healthy", "no_leaf", ()) == "status_no_leaf"


def test_pool_qc_refuses_sealed_paths_and_handles_empty_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    m = _load()
    trav = tmp_path / "sub" / ".." / "LeafTrace_sealed" / "pool.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pool_qc_filter.py",
            "--pool", str(trav),
            "--color-root", str(tmp_path),
            "--out", str(tmp_path / "out.csv"),
            "--report", str(tmp_path / "rep.json"),
        ],
    )
    with pytest.raises(PermissionError):
        m.main()

    vault = tmp_path / "vault"
    monkeypatch.setenv("LEAFTRACE_SEALED", str(vault))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pool_qc_filter.py",
            "--pool", str(vault / "pool.csv"),
            "--color-root", str(tmp_path),
            "--out", str(tmp_path / "out.csv"),
            "--report", str(tmp_path / "rep.json"),
        ],
    )
    with pytest.raises(PermissionError):
        m.main()

    monkeypatch.delenv("LEAFTRACE_SEALED", raising=False)
    empty_pool = tmp_path / "empty_pool.csv"
    empty_pool.write_text("relpath,class,group_id,sha256,origin\n", encoding="utf-8")
    out_csv = tmp_path / "out_empty.csv"
    rep_json = tmp_path / "rep_empty.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pool_qc_filter.py",
            "--pool", str(empty_pool),
            "--color-root", str(tmp_path),
            "--out", str(out_csv),
            "--report", str(rep_json),
        ],
    )
    m.main()
    assert out_csv.read_text(encoding="utf-8").strip() == "relpath,class,group_id,sha256,origin,qc_flags"

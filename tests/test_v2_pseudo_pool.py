"""v2 pseudo-label pool: train rows only, nothing from val or the training package."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "v2" / "pseudo_pool.py"


def _load():
    spec = importlib.util.spec_from_file_location("v2_pseudo_pool", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _row(rel, cls, grp, sha, split):
    return {"relpath": rel, "class": cls, "group_id": grp, "sha256": sha, "split": split}


def test_pool_keeps_train_only_and_drops_package_sources() -> None:
    m = _load()
    bs = "Tomato___Bacterial_spot"
    dev = [_row("a", bs, "g1", "s1", "train"), _row("b", bs, "g2", "s2", "train"),
           _row("c", bs, "g3", "s3", "val"), _row("d", bs, "g4", "s4", "excluded_near_dup")]
    unsplit = [{"relpath": "x", "class": "Tomato___Leaf_Mold", "group_id": "", "sha256": "s9"}]
    package = [{"source_sha256": "s2", "source_group_id": "g2"}]
    pool, rep = m.build_pool(dev, unsplit, package)
    assert [r["relpath"] for r in pool] == ["a", "x"]
    assert rep["dropped_already_in_train_package"] == 1
    assert not any(rep["leaks"].values())


def test_pool_refuses_a_train_row_that_shares_a_group_with_val() -> None:
    m = _load()
    bs = "Tomato___Bacterial_spot"
    dev = [_row("a", bs, "g1", "s1", "train"), _row("c", bs, "g1", "s3", "val")]
    with pytest.raises(AssertionError, match="leak"):
        m.build_pool(dev, [], [])


def test_dev_csv_with_test_rows_is_rejected(tmp_path: Path) -> None:
    m = _load()
    p = tmp_path / "dev.csv"
    p.write_text("relpath,class,group_id,sha256,split\na,c,g,s,test\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="test"):
        m.read_dev(p)


def test_pseudo_pool_refuses_sealed_paths_and_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    m = _load()
    trav = tmp_path / "sub" / ".." / "LeafTrace_sealed" / "dev.csv"
    with pytest.raises(PermissionError):
        m.read_dev(trav)
    with pytest.raises(PermissionError):
        m.read_train_package(tmp_path / "sub" / ".." / "LeafTrace_sealed" / "s1.zip")

    vault = tmp_path / "vault"
    monkeypatch.setenv("LEAFTRACE_SEALED", str(vault))
    with pytest.raises(PermissionError):
        m.read_dev(vault / "dev.csv")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pseudo_pool.py",
            "--dev-csv", str(vault / "dev.csv"),
            "--color-root", str(tmp_path / "color"),
            "--train-zip", str(tmp_path / "s1.zip"),
            "--out", str(tmp_path / "out.csv"),
            "--report", str(tmp_path / "rep.json"),
        ],
    )
    with pytest.raises(PermissionError):
        m.main()

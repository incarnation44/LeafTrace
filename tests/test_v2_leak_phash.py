"""v2 pseudo-label pool second leak check: SHA-256 and pHash hits are flagged."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _hamming(q, ref):
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.int32)
    x = (
        np.bitwise_xor(q[:, None], ref[None, :])
        .view(np.uint8)
        .reshape(len(q), len(ref), 8)
    )
    return lut[x].sum(axis=2).min(axis=1)


def test_flags_sha_and_near_phash_only():
    lp = _load("v2_leak_phash", "tools/v2/leak_phash.py")
    pool = [
        {"relpath": "a", "sha256": "s1"},  # same SHA as a test image
        {"relpath": "b", "sha256": "s2"},  # pHash 3 bits away from a val image
        {"relpath": "c", "sha256": "s3"},  # far from everything
    ]
    pool_hash = {
        "a": np.uint64(0xFF00),
        "b": np.uint64(0b111),
        "c": np.uint64(0xFFFFFFFFFFFFFFFF),
    }
    refs = {
        "val": [{"relpath": "v", "sha256": "x"}],
        "test_superset": [{"relpath": "t", "sha256": "s1"}],
    }
    ref_hashes = {
        "val": np.zeros((1, 8), dtype=np.uint64),
        "test_superset": np.full((1, 8), 0x00FF00FF00FF00FF, dtype=np.uint64),
    }
    hits, flagged = lp.check(pool, refs, pool_hash, ref_hashes, _hamming)
    assert flagged == {"a", "b"}
    assert hits["test_superset"]["sha256_hits"] == 1
    assert hits["val"]["phash_hits"] == 1  # only b (distance 3); a is 8 bits away
    assert hits["val"]["sha256_hits"] == 0


def test_refuses_sealed_paths(monkeypatch, tmp_path: Path):
    lp = _load("v2_leak_phash2", "tools/v2/leak_phash.py")
    import pytest

    with pytest.raises(SystemExit):
        lp.refuse_forbidden(Path("D:/x/test_manifest_pending_seal/split_v1_full.csv"))
    with pytest.raises(SystemExit):
        lp.refuse_forbidden(tmp_path / "sub" / ".." / "LeafTrace_sealed" / "a.csv")
    vault = tmp_path / "vault"
    monkeypatch.setenv("LEAFTRACE_SEALED", str(vault))
    with pytest.raises(SystemExit):
        lp.refuse_forbidden(vault / "a.csv")


def test_check_handles_empty_pool():
    lp = _load("v2_leak_phash3", "tools/v2/leak_phash.py")
    refs = {"val": [{"relpath": "v", "sha256": "x"}]}
    ref_hashes = {"val": np.zeros((1, 8), dtype=np.uint64)}
    hits, flagged = lp.check([], refs, {}, ref_hashes, _hamming)
    assert flagged == set()
    assert hits["val"]["sha256_hits"] == 0
    assert hits["val"]["phash_hits"] == 0

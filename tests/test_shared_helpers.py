"""Shared path guard, file hash and Dice helpers stay single-sourced."""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from leaftrace import paths
from leaftrace.evalkit import binary_dice
from leaftrace.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_SCRIPT = REPO_ROOT / "tools" / "phase4" / "train_unet_kaggle.py"
GUARDED_TOOLS = (
    "tools.eval_phase3",
    "tools.phase4.build_ds18_package",
    "tools.phase4.eval_unet_gates",
)
# Only the standalone Kaggle trainer may keep its own copies.
DUPLICATE_ALLOWLIST = {KAGGLE_SCRIPT}
SHARED_NAMES = {
    "_assert_safe_path": "leaftrace.paths.assert_safe_path",
    "assert_safe_path": "leaftrace.paths.assert_safe_path",
    "sha256_file": "leaftrace.hashing.sha256_file",
    "_sha256_file": "leaftrace.hashing.sha256_file",
    "binary_dice": "leaftrace.evalkit.metrics.binary_dice",
    "_dice": "leaftrace.evalkit.metrics.binary_dice",
}
CANONICAL_FILES = {
    REPO_ROOT / "src" / "leaftrace" / "paths.py",
    REPO_ROOT / "src" / "leaftrace" / "hashing.py",
    REPO_ROOT / "src" / "leaftrace" / "evalkit" / "metrics.py",
}


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (paths.ENV_REPO, paths.ENV_WORK, paths.ENV_DATA, paths.ENV_SEALED):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _load_kaggle() -> Any:
    name = "shared_helpers_kaggle_trainer"
    spec = importlib.util.spec_from_file_location(name, KAGGLE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_forbidden_tokens_cover_sealed_and_relabel() -> None:
    assert set(paths.SEALED_PATH_TOKENS) <= set(paths.FORBIDDEN_PATH_TOKENS)
    assert "04_ds17_relabel" in paths.FORBIDDEN_PATH_TOKENS


@pytest.mark.parametrize(
    "bad",
    [
        "D:/LeafTrace_sealed/a.csv",
        "C:\\LEAFTRACE_SEALED\\b.png",
        "/work/test_manifest_pending_seal/m.csv",
        "D:/LeafTrace_work/phase1/gimp_labeling/04_ds17_relabel_10_48h/mapping.csv",
        "C:\\work\\04_DS17_RELABEL\\x.png",
    ],
)
def test_assert_safe_path_refuses_tokens(clean_env: pytest.MonkeyPatch, bad: str) -> None:
    with pytest.raises(PermissionError):
        paths.assert_safe_path(bad)
    with pytest.raises(PermissionError):
        paths.assert_safe_path(Path(bad))


def test_assert_safe_path_refuses_env_sealed_root(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vault = tmp_path / "vault"
    clean_env.setenv(paths.ENV_SEALED, str(vault))
    with pytest.raises(PermissionError):
        paths.assert_safe_path(vault / "labels.csv")
    paths.assert_safe_path(tmp_path / "work" / "phase1" / "split_v1_dev.csv")
    paths.assert_safe_path("D:/LeafTrace_work/phase1/gimp_labeling/03_ds17_val_20")


@pytest.mark.parametrize("module_name", GUARDED_TOOLS)
def test_tools_use_the_shared_guard(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module._assert_safe_path is paths.assert_safe_path
    with pytest.raises(PermissionError):
        module._assert_safe_path(Path("D:/work/04_ds17_relabel/mapping.csv"))


def test_kaggle_copies_match_shared_helpers(tmp_path: Path) -> None:
    kaggle = _load_kaggle()
    assert tuple(kaggle.FORBIDDEN_PATH_TOKENS) == paths.FORBIDDEN_PATH_TOKENS

    blob = tmp_path / "blob.bin"
    blob.write_bytes(np.random.default_rng(0).bytes((1 << 20) + 17))
    assert kaggle.sha256_file(blob) == sha256_file(blob)

    rng = np.random.default_rng(1)
    cases = [(np.zeros((4, 4), bool), np.zeros((4, 4), bool))]
    cases.append((np.ones((4, 4), bool), np.zeros((4, 4), bool)))
    cases += [(rng.random((8, 8)) > 0.5, rng.random((8, 8)) > 0.5) for _ in range(20)]
    for pred, target in cases:
        assert kaggle.binary_dice(pred, target) == binary_dice(pred, target)


def test_sha256_file_streams_large_files(tmp_path: Path) -> None:
    data = np.random.default_rng(2).bytes(3 * (1 << 20) + 5)
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert sha256_file(path) == expected
    assert sha256_file(str(path)) == expected


def test_no_duplicate_helper_definitions() -> None:
    offenders: list[str] = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "tools"):
        for py in sorted(root.rglob("*.py")):
            if py in DUPLICATE_ALLOWLIST or py in CANONICAL_FILES:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in SHARED_NAMES:
                    rel = py.relative_to(REPO_ROOT).as_posix()
                    offenders.append(f"{rel}:{node.lineno} {node.name} -> {SHARED_NAMES[node.name]}")
    assert not offenders, "use the shared helper instead:\n" + "\n".join(offenders)


def test_gitignore_blocks_local_artifacts() -> None:
    lines = set((REPO_ROOT / ".gitignore").read_text(encoding="utf-8").split())
    for pattern in ("*.sqlite", "*.zip", "*.pth", "*.ckpt", "kaggle.json", ".ipynb_checkpoints/"):
        assert pattern in lines

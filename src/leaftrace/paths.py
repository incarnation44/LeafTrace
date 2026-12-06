"""Machine-independent default locations for LeafTrace folders.

Every default comes from an environment variable so the same code runs on
machines that keep LeafTrace on different drives (for example C: or D:):

- ``LEAFTRACE_REPO``   repository root (fallback: this checkout)
- ``LEAFTRACE_WORK``   work folder (fallback: ``<repo parent>/LeafTrace_work``)
- ``LEAFTRACE_DATA``   data folder (fallback: ``<repo>/data``)
- ``LEAFTRACE_SEALED`` sealed test folder (fallback: ``<repo parent>/LeafTrace_sealed``)

The sealed location is exposed only so path guards can refuse it; no default
in the code base points at it.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_REPO = "LEAFTRACE_REPO"
ENV_WORK = "LEAFTRACE_WORK"
ENV_DATA = "LEAFTRACE_DATA"
ENV_SEALED = "LEAFTRACE_SEALED"

SEALED_PATH_TOKENS: tuple[str, ...] = ("leaftrace_sealed", "test_manifest_pending_seal")
# Tokens no tool may read: sealed data plus the 48h intra-rater relabel set.
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (*SEALED_PATH_TOKENS, "04_ds17_relabel")

_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def repo_root() -> Path:
    """Return the repository root (``LEAFTRACE_REPO`` or this checkout)."""
    return _env_path(ENV_REPO) or _CHECKOUT_ROOT


def work_root() -> Path:
    """Return the work folder (``LEAFTRACE_WORK`` or a sibling ``LeafTrace_work``)."""
    return _env_path(ENV_WORK) or repo_root().parent / "LeafTrace_work"


def data_root() -> Path:
    """Return the data folder (``LEAFTRACE_DATA`` or ``<repo>/data``)."""
    return _env_path(ENV_DATA) or repo_root() / "data"


def sealed_root() -> Path:
    """Return the sealed folder location, for refusing access only."""
    return _env_path(ENV_SEALED) or repo_root().parent / "LeafTrace_sealed"


def _norm(path: str | Path) -> str:
    expanded = os.path.expanduser(str(path))
    return os.path.normpath(os.path.abspath(expanded)).replace("\\", "/").lower().rstrip("/")


def _real(path: str | Path) -> str:
    expanded = os.path.expanduser(str(path))
    return os.path.normpath(os.path.realpath(expanded)).replace("\\", "/").lower().rstrip("/")


def _under_root(target: str, root: str) -> bool:
    return target == root or target.startswith(root + "/")


def _path_candidates(path: str | Path) -> tuple[str, str, str]:
    raw = str(path).replace("\\", "/").lower()
    return raw, _norm(path), _real(path)


def is_sealed_path(path: str | Path) -> bool:
    """Return True if ``path`` names sealed data by token or lies under ``sealed_root()``."""
    raw, norm_target, real_target = _path_candidates(path)
    if any(
        token in candidate
        for candidate in (raw, norm_target, real_target)
        for token in SEALED_PATH_TOKENS
    ):
        return True
    sealed = sealed_root()
    return _under_root(norm_target, _norm(sealed)) or _under_root(real_target, _real(sealed))


def assert_safe_path(path: str | Path) -> None:
    """Raise PermissionError for sealed data, pending test manifests or relabel sets.

    Matching is case-insensitive and ignores the path separator style, resolves
    relative paths, ``~`` prefixes and symlinks, and refuses any path under
    ``sealed_root()`` as well.
    """
    candidates = _path_candidates(path)
    if any(
        token in candidate
        for candidate in candidates
        for token in FORBIDDEN_PATH_TOKENS
    ) or is_sealed_path(path):
        raise PermissionError(f"Access to sealed path is forbidden: {path}")

"""Cross-platform CI hygiene tests to catch Windows-vs-Linux failures before push."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "tools", "tests")


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for rel in CODE_DIRS:
        root = REPO_ROOT / rel
        if root.is_dir():
            files.extend(sorted(root.rglob("*.py")))
    return files


def test_python_files_utf8_and_no_shebang() -> None:
    """Prevent Unix-only Ruff EXE001 surprises and non-UTF-8 encoding errors."""
    shebang_hits: list[str] = []
    for path in _iter_python_files():
        text = path.read_text(encoding="utf-8")
        if text.startswith("#!"):
            shebang_hits.append(str(path.relative_to(REPO_ROOT)))
    assert not shebang_hits, f"Remove shebangs (POSIX +x mismatch on Windows): {shebang_hits}"


def test_config_and_docs_are_valid_utf8() -> None:
    """Ensure workflow, profile, and ADR files decode cleanly as UTF-8 on Linux."""
    targets = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        *sorted((REPO_ROOT / "profiles").glob("*.json")),
        *sorted((REPO_ROOT / "docs" / "DECISIONS").glob("*.md")),
    ]
    for path in targets:
        if path.is_file():
            path.read_text(encoding="utf-8")


def test_github_actions_workflow_invariants() -> None:
    """Guard against recurring Ubuntu CI regressions (env in job if, missing Qt6 libs)."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"
    text = ci_path.read_text(encoding="utf-8")

    # Job-level `if:` cannot reference `env.` context in GitHub Actions
    bad_if = re.findall(r"^\s*if:\s*.*\benv\.", text, flags=re.MULTILINE)
    assert not bad_if, f"GitHub Actions job-level `if:` must use vars./inputs., not env.: {bad_if}"

    # Lockfile integrity must be enforced in CI
    assert "uv sync --locked" in text
    assert "ruff check src tools tests" in text

    # PySide6 tests require headless Qt6 libraries and offscreen platform on Ubuntu
    if (REPO_ROOT / "tests" / "test_gui_smoke.py").is_file():
        assert "libegl1" in text, "Ubuntu CI needs libegl1 for PySide6 tests"
        assert "QT_QPA_PLATFORM: offscreen" in text, "Ubuntu CI needs QT_QPA_PLATFORM: offscreen"


def test_pyproject_pins_cross_platform_ruff_config() -> None:
    """Verify pyproject.toml explicitly aligns Windows and Linux Ruff rule behavior."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.ruff]" in text
    assert "EXE001" in text

"""Path defaults come from LEAFTRACE_* env vars, never from a fixed drive letter."""
from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

import pytest

from leaftrace import paths
from leaftrace.cli.main import _collect_inputs
from leaftrace.cli.main import main as cli_main
from leaftrace.core.io import load_image_srgb
from leaftrace.core.pipeline import analyze_image, load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_NAMES = (paths.ENV_REPO, paths.ENV_WORK, paths.ENV_DATA, paths.ENV_SEALED)
DRIVE_LITERAL = re.compile(r"""["'][A-Za-z]:[/\\]+LeafTrace""", re.IGNORECASE)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_fallbacks_follow_checkout(clean_env: pytest.MonkeyPatch) -> None:
    assert paths.repo_root() == REPO_ROOT
    assert paths.work_root() == REPO_ROOT.parent / "LeafTrace_work"
    assert paths.data_root() == REPO_ROOT / "data"
    assert paths.sealed_root() == REPO_ROOT.parent / "LeafTrace_sealed"


def test_env_overrides(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clean_env.setenv(paths.ENV_REPO, str(tmp_path / "repo"))
    assert paths.repo_root() == tmp_path / "repo"
    assert paths.work_root() == tmp_path / "LeafTrace_work"
    assert paths.data_root() == tmp_path / "repo" / "data"

    clean_env.setenv(paths.ENV_WORK, str(tmp_path / "w"))
    clean_env.setenv(paths.ENV_DATA, str(tmp_path / "d"))
    clean_env.setenv(paths.ENV_SEALED, str(tmp_path / "s"))
    assert paths.work_root() == tmp_path / "w"
    assert paths.data_root() == tmp_path / "d"
    assert paths.sealed_root() == tmp_path / "s"


def test_blank_env_uses_fallback(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(paths.ENV_WORK, "   ")
    assert paths.work_root() == REPO_ROOT.parent / "LeafTrace_work"


def test_sealed_detection(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    clean_env.setenv(paths.ENV_SEALED, str(vault))
    assert paths.is_sealed_path(vault)
    assert paths.is_sealed_path(vault / "x" / "y.csv")
    assert paths.is_sealed_path("C:\\LeafTrace_sealed\\a.csv")
    assert paths.is_sealed_path("C:/LeafTrace_work/phase1/test_manifest_pending_seal/m.csv")
    assert not paths.is_sealed_path(tmp_path / "vault2" / "a.csv")
    assert not paths.is_sealed_path(tmp_path / "work" / "phase1" / "split_v1_dev.csv")


def test_path_guards_resolve_relative_tilde_and_links(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Relative paths inside forbidden dirs, ~ prefixes, and symlinks/junctions are blocked."""
    # 1. Relative path when cwd is inside a forbidden or sealed directory.
    relabel_dir = tmp_path / "04_ds17_relabel_10_48h"
    relabel_dir.mkdir()
    pending_dir = tmp_path / "test_manifest_pending_seal"
    pending_dir.mkdir()

    clean_env.chdir(relabel_dir)
    assert not paths.is_sealed_path("mapping.csv")  # relabel is forbidden, not sealed
    with pytest.raises(PermissionError):
        paths.assert_safe_path("mapping.csv")

    clean_env.chdir(pending_dir)
    assert paths.is_sealed_path("manifest.csv")
    with pytest.raises(PermissionError):
        paths.assert_safe_path("manifest.csv")

    clean_env.chdir(tmp_path)

    # 2. Tilde (~) prefix must expand consistently with LEAFTRACE_SEALED.
    fake_home = tmp_path / "fake_home"
    vault = fake_home / "vault"
    vault.mkdir(parents=True)
    clean_env.setenv("HOME", str(fake_home))
    clean_env.setenv("USERPROFILE", str(fake_home))
    clean_env.setenv(paths.ENV_SEALED, "~/vault")
    assert paths.is_sealed_path("~/vault/labels.csv")
    with pytest.raises(PermissionError):
        paths.assert_safe_path("~/vault/labels.csv")
    assert not paths.is_sealed_path("~/vault2/labels.csv")

    # 3. Symlink (POSIX) or directory junction (Windows) pointing into sealed/relabel dirs.
    def _make_dir_link(link_path: Path, target_dir: Path) -> None:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(target_dir), str(link_path))
        else:
            link_path.symlink_to(target_dir, target_is_directory=True)

    def _remove_dir_link(link_path: Path) -> None:
        if link_path.exists() or link_path.is_symlink():
            if sys.platform == "win32":
                os.rmdir(link_path)
            else:
                link_path.unlink()

    sealed_link = tmp_path / "safe_alias_sealed"
    relabel_link = tmp_path / "safe_alias_relabel"
    try:
        _make_dir_link(sealed_link, vault)
        _make_dir_link(relabel_link, relabel_dir)
        assert paths.is_sealed_path(sealed_link / "labels.csv")
        with pytest.raises(PermissionError):
            paths.assert_safe_path(sealed_link / "labels.csv")
        assert not paths.is_sealed_path(relabel_link / "mapping.csv")
        with pytest.raises(PermissionError):
            paths.assert_safe_path(relabel_link / "mapping.csv")
    finally:
        _remove_dir_link(sealed_link)
        _remove_dir_link(relabel_link)


def test_no_default_points_at_sealed(clean_env: pytest.MonkeyPatch) -> None:
    for value in (paths.repo_root(), paths.work_root(), paths.data_root()):
        assert not paths.is_sealed_path(value)


@pytest.mark.parametrize(
    "module_name",
    ["tools.eval_phase3", "tools.phase4.build_ds18_package", "tools.phase4.eval_unet_gates"],
)
def test_tool_guards_refuse_env_sealed_root(
    clean_env: pytest.MonkeyPatch, tmp_path: Path, module_name: str
) -> None:
    module = importlib.import_module(module_name)
    vault = tmp_path / "custom_vault"
    clean_env.setenv(paths.ENV_SEALED, str(vault))
    with pytest.raises(PermissionError):
        module._assert_safe_path(vault / "labels.csv")
    module._assert_safe_path(tmp_path / "work" / "phase1" / "split_v1_dev.csv")


def test_tool_defaults_follow_work_env(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clean_env.setenv(paths.ENV_WORK, str(tmp_path / "w"))
    clean_env.setenv(paths.ENV_DATA, str(tmp_path / "d"))
    module = importlib.reload(importlib.import_module("tools.eval_phase3"))
    try:
        assert module.DEFAULT_SPLIT_DEV_CSV == tmp_path / "w" / "phase1" / "split_v1_dev.csv"
        assert module.DEFAULT_DS19_DIR == tmp_path / "d" / "raw" / "ds19_paper_bg"
    finally:
        clean_env.delenv(paths.ENV_WORK)
        clean_env.delenv(paths.ENV_DATA)
        importlib.reload(module)


def test_no_drive_letter_literals_in_src_and_tools() -> None:
    hits: list[str] = []
    for rel in ("src", "tools"):
        for path in sorted((REPO_ROOT / rel).rglob("*.py")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if DRIVE_LITERAL.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")
    assert not hits, f"Hardcoded drive paths; use leaftrace.paths instead: {hits}"


def test_runtime_loaders_and_cli_refuse_sealed_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The public pipeline, CLI input collector, and CLI entrypoint must refuse sealed paths."""
    fake_path = tmp_path / ("Leaf" + "Trace_sealed") / "leaf.png"
    profile = load_profile()

    with pytest.raises(PermissionError):
        load_image_srgb(fake_path)
    with pytest.raises(PermissionError):
        analyze_image(fake_path, profile)
    with pytest.raises(PermissionError):
        _collect_inputs(fake_path)

    assert cli_main(["analyze", str(fake_path)]) == 2
    assert "forbidden" in capsys.readouterr().err.lower()

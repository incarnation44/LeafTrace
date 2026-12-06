"""tools/phase4/colab_cli_runner.py with a fake runner (no Colab CLI needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.phase4 import colab_cli_runner as ccr


class FakeRunner:
    def __init__(self, fail: str | None = None, stop_rc: int = 0) -> None:
        self.calls: list[ccr.Step] = []
        self.fail = fail
        self.stop_rc = stop_rc

    def __call__(self, step: ccr.Step) -> ccr.StepResult:
        self.calls.append(step)
        if step.name == "stop":
            return ccr.StepResult(step.name, self.stop_rc, "")
        rc = 1 if step.name == self.fail else 0
        out = "name, memory.total\nTesla T4, 15360 MiB\n" if step.name == "gpu" else f"{step.name} ok\n"
        return ccr.StepResult(step.name, rc, out)


def _nb(tmp_path: Path) -> Path:
    nb = tmp_path / "nb.ipynb"
    nb.write_text('{"cells": []}', encoding="utf-8")
    return nb


def test_default_notebook_exists() -> None:
    assert ccr.DEFAULT_NOTEBOOK.is_file()


def test_check_gpu_blocks_premium_without_flag() -> None:
    assert ccr.check_gpu("t4", False) == "T4"
    for gpu in ccr.PREMIUM_GPUS:
        with pytest.raises(ValueError, match="allow-premium-gpu"):
            ccr.check_gpu(gpu, False)
        assert ccr.check_gpu(gpu.lower(), True) == gpu
    with pytest.raises(ValueError, match="unknown"):
        ccr.check_gpu("V100", True)


def test_run_success_writes_evidence_and_stops(tmp_path: Path) -> None:
    fake = FakeRunner()
    ev = tmp_path / "ev"
    rc = ccr.main(["run", "--notebook", str(_nb(tmp_path)), "--evidence-dir", str(ev)], runner=fake)
    assert rc == 0
    names = [s.name for s in fake.calls]
    assert names[0] == "usage_before" and names[-1] == "stop"
    assert names.index("drivemount") < names.index("notebook")
    new = next(s for s in fake.calls if s.name == "new")
    assert new.argv[-2:] == ("--gpu", "T4")
    meta = json.loads((ev / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["stopped"] is True and meta["failed_step"] is None
    assert len(meta["notebook_sha256"]) == 64
    assert "Tesla T4" in (ev / "gpu.txt").read_text(encoding="utf-8")
    for f in ("usage_before.txt", "usage_after.txt", "status.txt", "notebook_stdout.txt"):
        assert (ev / f).is_file()


def test_run_failure_still_stops(tmp_path: Path) -> None:
    fake = FakeRunner(fail="notebook")
    ev = tmp_path / "ev"
    rc = ccr.main(["run", "--notebook", str(_nb(tmp_path)), "--evidence-dir", str(ev)], runner=fake)
    assert rc == 1
    names = [s.name for s in fake.calls]
    assert "log" not in names and names[-1] == "stop"
    meta = json.loads((ev / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["failed_step"] == "notebook" and meta["stopped"] is True


def test_run_reports_failed_stop(tmp_path: Path) -> None:
    fake = FakeRunner(stop_rc=1)
    rc = ccr.main(
        ["run", "--notebook", str(_nb(tmp_path)), "--evidence-dir", str(tmp_path / "ev")], runner=fake
    )
    assert rc == 1


def test_run_refuses_premium_gpu_before_any_call(tmp_path: Path) -> None:
    fake = FakeRunner()
    rc = ccr.main(
        ["run", "--gpu", "A100", "--notebook", str(_nb(tmp_path)), "--evidence-dir", str(tmp_path / "ev")],
        runner=fake,
    )
    assert rc == 2 and fake.calls == []


def test_plan_prints_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ccr.main(["plan", "--notebook", str(_nb(tmp_path))]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "colab usage"
    assert out[-1] == f"colab stop -s {ccr.DEFAULT_SESSION}"
    assert any("nvidia-smi" in line for line in out)


def test_check_saves_usage_and_prints_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeRunner()
    assert ccr.main(["check", "--evidence-dir", str(tmp_path)], runner=fake) == 0
    assert [s.argv for s in fake.calls] == [("colab", "usage")]
    assert (tmp_path / "usage_check.txt").is_file()
    assert "Subscription" in capsys.readouterr().out


def test_subprocess_runner_streams_output_and_feeds_stdin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Output is echoed as it comes (a sign-in URL is visible) and still recorded."""
    import sys

    run = ccr.subprocess_runner(tmp_path)
    code = "import sys; print('open https://example.invalid/auth'); print(sys.stdin.read().strip())"
    res = run(ccr.Step("x", (sys.executable, "-c", code), stdin="hello\n"))
    assert res.returncode == 0
    assert res.stdout == "open https://example.invalid/auth\nhello\n"
    assert "open https://example.invalid/auth" in capsys.readouterr().out


def test_subprocess_runner_keeps_stderr_on_failure(tmp_path: Path) -> None:
    import sys

    run = ccr.subprocess_runner(tmp_path)
    code = "import sys; print('out'); sys.stderr.write('boom' + chr(10)); sys.exit(3)"
    res = run(ccr.Step("x", (sys.executable, "-c", code)))
    assert res.returncode == 3
    assert res.stdout == "out\nboom\n"

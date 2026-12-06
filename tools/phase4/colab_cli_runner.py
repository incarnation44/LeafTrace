"""Run the backbone notebook on a Colab GPU from a terminal with the Colab CLI.

The notebook ``tools/phase4/colab/backbone_experiments.ipynb`` normally needs a
browser tab kept open. This tool drives the official Colab CLI
(https://github.com/googlecolab/google-colab-cli, Linux and macOS only, so use
WSL or a Linux machine on Windows) instead and keeps the evidence of the run.

Modes
-----
``check``
    Save ``colab usage`` (unit balance and rate) and print what to look at to
    confirm the Google AI Pro compute units are applied to the signed-in account.
    Starts no runtime and spends no units.

``plan``
    Print the commands ``run`` would execute, without running anything.

``run``
    ``colab usage`` -> ``colab new --gpu`` -> GPU name -> ``colab drivemount`` ->
    ``colab exec -f <notebook>`` -> ``colab log`` -> ``colab usage`` and always
    ``colab stop`` at the end, even when a step fails. Writes ``run_meta.json``
    (notebook sha256, GPU, start/end time, exit codes) and the logs into
    ``--evidence-dir``.

Only T4 is allowed by default. L4, A100, G4 and H100 need ``--allow-premium-gpu``
so units are not spent on a larger card by accident; the small segmentation
models here are not expected to gain much from them (not measured).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TextIO

from leaftrace.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NOTEBOOK = REPO_ROOT / "tools" / "phase4" / "colab" / "backbone_experiments.ipynb"
DEFAULT_SESSION = "leaftrace-bb"
DEFAULT_GPUS = ("T4",)
PREMIUM_GPUS = ("L4", "A100", "G4", "H100")
GPU_QUERY = "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"

ENTITLEMENT_HELP = """\
Google AI Pro 200 units check (no runtime is started):
  1. The balance above should be about 200 at the start of the billing month.
     0 or no balance means the account signed in here has no units.
  2. Colab web, top right: the signed-in Google account must be the one that
     pays for Google AI Pro. The CLI uses its own sign-in: `colab logout`, then
     run any colab command again to sign in with the right account.
  3. Colab web > Settings > Subscription should show the Google AI plan.
     An upgrade banner or locked L4/A100 in the runtime menu usually means a
     different account, a free trial, or a family-plan member (no units).
  4. https://colab.research.google.com/signup shows the current plan.
"""


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    stdin: str | None = None
    output: str | None = None  # file name in the evidence dir for stdout


@dataclass(frozen=True)
class StepResult:
    name: str
    returncode: int
    stdout: str


Runner = Callable[[Step], StepResult]


def check_gpu(gpu: str, allow_premium: bool) -> str:
    gpu = gpu.upper()
    if gpu in DEFAULT_GPUS:
        return gpu
    if gpu in PREMIUM_GPUS:
        if not allow_premium:
            raise ValueError(f"{gpu} spends more units per hour; pass --allow-premium-gpu to use it")
        return gpu
    raise ValueError(f"unknown GPU {gpu!r}; choose from {DEFAULT_GPUS + PREMIUM_GPUS}")


def build_run_steps(session: str, gpu: str, notebook: Path, log_name: str = "colab_log.md") -> tuple[
    list[Step], Step
]:
    """Return the main steps and the stop step that always runs last."""
    s = ("-s", session)
    steps = [
        Step("usage_before", ("colab", "usage"), output="usage_before.txt"),
        Step("new", ("colab", "new", *s, "--gpu", gpu)),
        Step("status", ("colab", "status", *s), output="status.txt"),
        Step("gpu", ("colab", "exec", *s), stdin=GPU_QUERY, output="gpu.txt"),
        Step("drivemount", ("colab", "drivemount", *s)),
        Step("notebook", ("colab", "exec", *s, "-f", str(notebook)), output="notebook_stdout.txt"),
        Step("log", ("colab", "log", *s, "-o", log_name)),
        Step("usage_after", ("colab", "usage"), output="usage_after.txt"),
    ]
    stop = Step("stop", ("colab", "stop", *s))
    return steps, stop


def _tee(stream: IO[str], sink: TextIO, buf: list[str]) -> None:
    for line in iter(stream.readline, ""):
        buf.append(line)
        sink.write(line)
        sink.flush()
    stream.close()


def subprocess_runner(cwd: Path) -> Runner:
    """Run a step while echoing its output live and keeping a copy.

    Output is shown as it arrives (not after the command ends), so a first-run
    Google sign-in URL from ``colab`` is visible, and stdin stays attached to the
    terminal for steps without ``stdin`` so a pasted auth code reaches ``colab``.
    """

    def run(step: Step) -> StepResult:
        print("$", " ".join(step.argv), flush=True)
        proc = subprocess.Popen(
            list(step.argv),
            stdin=subprocess.PIPE if step.stdin is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
        )
        out_buf: list[str] = []
        err_buf: list[str] = []
        readers = [
            threading.Thread(target=_tee, args=(proc.stdout, sys.stdout, out_buf), daemon=True),
            threading.Thread(target=_tee, args=(proc.stderr, sys.stderr, err_buf), daemon=True),
        ]
        for t in readers:
            t.start()
        if step.stdin is not None:
            assert proc.stdin is not None
            proc.stdin.write(step.stdin)
            proc.stdin.close()
        returncode = proc.wait()
        for t in readers:
            t.join()
        out = "".join(out_buf) + ("".join(err_buf) if returncode else "")
        return StepResult(step.name, returncode, out)

    return run


def execute(
    steps: Sequence[Step], stop: Step, runner: Runner, evidence_dir: Path, meta: dict
) -> int:
    """Run ``steps`` until one fails, always run ``stop``, write evidence. Return exit code."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    results: list[StepResult] = []
    meta["started_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    failed: str | None = None
    try:
        for step in steps:
            res = runner(step)
            results.append(res)
            if step.output:
                (evidence_dir / step.output).write_text(res.stdout, encoding="utf-8")
            if res.returncode != 0:
                failed = step.name
                break
    finally:
        res = runner(stop)
        results.append(res)
        meta["finished_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        meta["steps"] = [{"name": r.name, "returncode": r.returncode} for r in results]
        meta["failed_step"] = failed
        meta["stopped"] = res.returncode == 0
        (evidence_dir / "run_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if failed:
        print(f"step {failed!r} failed; runtime stop {'ok' if meta['stopped'] else 'FAILED'}",
              file=sys.stderr)
        return 1
    if not meta["stopped"]:
        print("runtime stop FAILED: run `colab sessions` and `colab stop` by hand", file=sys.stderr)
        return 1
    return 0


def _require_cli() -> None:
    if sys.platform.startswith("win"):
        raise SystemExit("Colab CLI supports Linux and macOS only; run this from WSL or a Linux machine")
    if shutil.which("colab") is None:
        raise SystemExit("colab not found: uv tool install google-colab-cli")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("check", help="save `colab usage` and show how to confirm the 200 units")
    c.add_argument("--evidence-dir", type=Path, default=None)

    for name in ("plan", "run"):
        r = sub.add_parser(name)
        r.add_argument("--gpu", default="T4")
        r.add_argument("--allow-premium-gpu", action="store_true")
        r.add_argument("--session", default=DEFAULT_SESSION)
        r.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
        r.add_argument("--evidence-dir", type=Path, required=(name == "run"))
    return p


def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "check":
        if runner is None:
            _require_cli()
            runner = subprocess_runner(Path.cwd())
        res = runner(Step("usage", ("colab", "usage")))
        if args.evidence_dir:
            args.evidence_dir.mkdir(parents=True, exist_ok=True)
            (args.evidence_dir / "usage_check.txt").write_text(res.stdout, encoding="utf-8")
        print(ENTITLEMENT_HELP)
        return res.returncode

    try:
        gpu = check_gpu(args.gpu, args.allow_premium_gpu)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    notebook = args.notebook.resolve()
    if not notebook.is_file():
        print(f"notebook not found: {notebook}", file=sys.stderr)
        return 2

    if args.mode == "plan":
        steps, stop = build_run_steps(args.session, gpu, notebook)
        for step in [*steps, stop]:
            line = " ".join(step.argv)
            print(f"{line} <<< {step.stdin.strip()}" if step.stdin else line)
        return 0

    evidence = args.evidence_dir.resolve()
    steps, stop = build_run_steps(args.session, gpu, notebook, str(evidence / "colab_log.md"))
    meta = {
        "session": args.session,
        "gpu_requested": gpu,
        "notebook": notebook.name,
        "notebook_sha256": sha256_file(notebook),
    }
    if runner is None:
        _require_cli()
        runner = subprocess_runner(REPO_ROOT)
    return execute(steps, stop, runner, evidence, meta)


if __name__ == "__main__":
    raise SystemExit(main())

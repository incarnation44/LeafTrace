"""Build the Rust core (native + wasm32) and compare it with the Python core end to end.

Steps: Python dumps (DS-11 55 cases, extended 221 cases, numeric primitives) into a work
folder outside the repository, `cargo build`, then the stage-by-stage checks natively and in
WASM (Node), then the web U-Net post-processing parity (`tests/test_web_parity.py` against the
fresh lt_core.wasm, no skips allowed). Writes <work>/port_check_summary.json and exits non-zero on any mismatch.

Usage (repository root; needs cargo with the wasm32-unknown-unknown target and Node 18+):
    uv run python -m tools.phase5.run_port_checks --work <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from leaftrace.paths import assert_safe_path

REPO = Path(__file__).resolve().parents[2]
RUST = REPO / "rust"
WASM = RUST / "target" / "wasm32-unknown-unknown" / "release" / "lt_core.wasm"
EXE = ".exe" if sys.platform == "win32" else ""


def run(cmd: list[str], cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(
        cmd, cwd=cwd, text=True, encoding="utf-8", errors="replace", capture_output=True, check=False
    )


def must(cmd: list[str], cwd: Path = REPO) -> None:
    res = run(cmd, cwd)
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-4000:])
        sys.stderr.write(res.stderr[-4000:])
        raise SystemExit(f"command failed: {' '.join(cmd)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--fresh", action="store_true", help="re-create the Python dumps")
    a = ap.parse_args(argv)
    work = a.work.resolve()
    assert_safe_path(work)
    work.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-m"]
    dumps = {"ds11": work / "golden_ds11", "ext": work / "golden_ext"}
    for name, d in dumps.items():
        if a.fresh and d.exists():
            shutil.rmtree(d)
        if not (d / "INDEX.json").exists():
            must([*py, "tools.phase5.dump_golden", "--set", name, "--out", str(d)])
    prims = work / "primitives.bin"
    if a.fresh or not prims.exists():
        must([*py, "tools.phase5.dump_primitives", "--out", str(prims)])

    must(["cargo", "build", "--release", "--locked"], RUST)
    must(["cargo", "build", "--release", "--locked", "-p", "lt_core", "--lib", "--target", "wasm32-unknown-unknown"], RUST)
    bin_dir = RUST / "target" / "release"
    js = RUST / "lt_check" / "js"

    results: dict[str, object] = {}
    ok = True
    for name, d in dumps.items():
        for target, cmd in (
            ("native", [str(bin_dir / f"golden_check{EXE}"), str(d), "--json", str(work / f"{name}_native.json")]),
            ("wasm", ["node", str(js / "golden_check_wasm.mjs"), str(WASM), str(d), "--json", str(work / f"{name}_wasm.json")]),
        ):
            rep_path = work / f"{name}_{target}.json"
            rep_path.unlink(missing_ok=True)
            res = run(cmd)
            (work / f"{name}_{target}.tsv").write_text(res.stdout, encoding="utf-8")
            if res.returncode not in (0, 1) or not rep_path.exists():
                sys.stdout.write(res.stdout[-4000:])
                sys.stderr.write(res.stderr[-4000:])
                raise SystemExit(f"{name}_{target} checker failed (exit {res.returncode})")
            summary = json.loads(rep_path.read_text(encoding="utf-8"))
            results[f"{name}_{target}"] = {k: summary[k] for k in ("n_cases", "n_stage_checks", "n_fail")}
            ok &= res.returncode == 0 and summary["n_fail"] == 0
    for target, cmd in (
        ("native", [str(bin_dir / f"prim_check{EXE}"), str(prims), "--json", str(work / "primitives_native.json")]),
        ("wasm", ["node", str(js / "prim_check_wasm.mjs"), str(WASM), str(prims), "--json", str(work / "primitives_wasm.json")]),
    ):
        rep_path = work / f"primitives_{target}.json"
        rep_path.unlink(missing_ok=True)
        res = run(cmd)
        if res.returncode not in (0, 1) or not rep_path.exists():
            sys.stdout.write(res.stdout[-4000:])
            sys.stderr.write(res.stderr[-4000:])
            raise SystemExit(f"primitives_{target} checker failed (exit {res.returncode})")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        results[f"primitives_{target}"] = {
            "gate_mismatches": rep["gate_mismatches"],
            "sections": {s["name"]: [s["checked"], s["mismatched"], s["gate"]] for s in rep["sections"]},
            "info": next((s["note"] for s in rep["sections"] if s["name"] == "info_hue_hypot"), ""),
        }
        ok &= res.returncode == 0 and rep["gate_mismatches"] == 0
    # 웹 U-Net 후처리(lt_unet_post)·32열 CSV를 Python과 대조(tests/test_web_parity.py, 방금 만든 wasm)
    web = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(REPO / "tests" / "test_web_parity.py")],
        cwd=REPO, text=True, encoding="utf-8", errors="replace", capture_output=True, check=False,
        env={**os.environ, "LT_CORE_WASM": str(WASM)},
    )
    (work / "web_parity.txt").write_text(web.stdout + web.stderr, encoding="utf-8")
    web_ok = web.returncode == 0 and " skipped" not in web.stdout
    results["web_parity"] = {"returncode": web.returncode, "tail": web.stdout.strip().splitlines()[-1:]}
    ok &= web_ok
    idx = {name: json.loads((d / "INDEX.json").read_text(encoding="utf-8")) for name, d in dumps.items()}
    summary = {
        "ok": ok,
        "wasm_sha256": hashlib.sha256(WASM.read_bytes()).hexdigest(),
        "golden_aggregate_sha256": {k: v["aggregate_sha256"] for k, v in idx.items()},
        "primitives_sha256": hashlib.sha256(prims.read_bytes()).hexdigest(),
        "python_env": idx["ds11"]["env"],
        "results": results,
    }
    (work / "port_check_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

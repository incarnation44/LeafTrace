"""Python core vs Rust core (native + WASM) on a folder of real photos, in batches.

Real photos are large (a 4000x3000 input plus 1024 px Lab stages is ~50 MB of golden data per
case), so the photos are dumped and checked a batch at a time and each batch folder is deleted
after both checkers ran (``--keep`` keeps them). Only hashes and per-case results stay.

Writes to <work>:
    photo_parity_summary.json   totals, per-stage failures, input/golden hashes, environment
    photo_parity_cases.tsv      one row per photo: source hash, sizes, Python results, PASS/FAIL per stage
    golden_SHA256SUMS.txt       every golden stage file hash (all batches)

Usage (repository root; needs cargo with the wasm32-unknown-unknown target and Node 18+):
    uv run python -m tools.phase5.run_photo_parity --src <photo_dir> --work <dir> \
        [--inventory <inventory.csv>] [--batch 8] [--keep] [--targets native,wasm] [--wasm <lt_core.wasm>]

``--targets wasm --wasm <file>`` checks only the WASM build with a prebuilt module and needs no
Rust toolchain (Node only); the module's SHA-256 is recorded in the summary.

The optional inventory is a CSV with ``sha256`` (and ``relpath``) columns, e.g. the phase1
``ds19_paper_bg_inventory.csv``; every photo's SHA-256 must be listed there.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from leaftrace.paths import assert_safe_path
from tools.phase5.dump_golden import list_photos
from tools.phase5.run_port_checks import EXE, RUST, WASM, must, run

STAGES = ("1_int_area", "2_det_lab", "3_leaf_seg", "4_lesion", "5_quantify", "6_qc", "7_record")


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _inventory_check(inv: Path, sources: list[dict[str, str]]) -> dict[str, object]:
    assert_safe_path(inv)
    with inv.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    inv_sha = {r["sha256"].lower() for r in rows if r.get("sha256")}
    src_sha = {s["sha256"] for s in sources}
    missing = sorted(s["relpath"] for s in sources if s["sha256"] not in inv_sha)
    return {
        "inventory_sha256": hashlib.sha256(inv.read_bytes()).hexdigest(),
        "inventory_rows": len(rows),
        "photos": len(sources),
        "photos_not_in_inventory": missing,
        "inventory_not_in_folder": len(inv_sha - src_sha),
        "match": not missing and len(inv_sha - src_sha) == 0,
    }


def dump_index(bdir: Path, res: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """INDEX.json of one dumped batch; fail only when the dump itself did not finish."""
    index_path = bdir / "INDEX.json"
    if res.returncode not in (0, 1) or not index_path.exists():
        sys.stdout.write(res.stdout[-4000:])
        sys.stderr.write(res.stderr[-4000:])
        raise SystemExit(f"golden dump failed for {bdir.name} (exit {res.returncode})")
    return json.loads(index_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--inventory", type=Path)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--keep", action="store_true", help="keep the per-batch golden folders")
    ap.add_argument("--targets", default="native,wasm", help="comma list: native, wasm")
    ap.add_argument("--wasm", type=Path, help="prebuilt lt_core.wasm (skips the cargo build for WASM)")
    a = ap.parse_args(argv)
    if a.batch <= 0:
        raise SystemExit(f"--batch must be positive, got {a.batch}")
    targets = list(dict.fromkeys(t.strip() for t in a.targets.split(",") if t.strip()))
    if not targets or any(t not in ("native", "wasm") for t in targets):
        raise SystemExit("--targets must list native and/or wasm")
    wasm = a.wasm.resolve() if a.wasm else WASM
    if "wasm" in targets and a.wasm is not None and not wasm.is_file():
        raise SystemExit(f"WASM file not found: {wasm}")
    src, work = a.src.resolve(), a.work.resolve()
    assert_safe_path(src)
    assert_safe_path(work)
    if a.inventory:
        assert_safe_path(a.inventory)
    work.mkdir(parents=True, exist_ok=True)
    n = len(list_photos(src))
    if n == 0:
        raise SystemExit(f"no photos under {src}")

    if "native" in targets:
        must(["cargo", "build", "--release", "--locked"], RUST)
    if "wasm" in targets and a.wasm is None:
        must(["cargo", "build", "--release", "--locked", "-p", "lt_core", "--lib", "--target", "wasm32-unknown-unknown"], RUST)
    golden_check = RUST / "target" / "release" / f"golden_check{EXE}"
    js = RUST / "lt_check" / "js" / "golden_check_wasm.mjs"
    py = [sys.executable, "-m"]

    sources: list[dict[str, str]] = []
    cases: list[dict[str, object]] = []
    sums: list[str] = []
    env: dict[str, object] = {}
    fails = {t: dict.fromkeys(STAGES, 0) for t in targets}
    all_consistent = True
    for start in range(0, n, a.batch):
        bdir = work / f"batch_{start:04d}"
        if bdir.exists():
            shutil.rmtree(bdir)
        # dump_golden exits 1 when a Python record is inconsistent; that is a result to
        # record (python_records_consistent), not a reason to stop the whole run.
        dump = run([*py, "tools.phase5.dump_golden", "--set", "dir", "--src", str(src), "--out", str(bdir),
                    "--start", str(start), "--count", str(a.batch)])
        index = dump_index(bdir, dump)
        env = index["env"]
        all_consistent &= bool(index["all_records_consistent"])
        src_rows = _read_tsv(bdir / "sources.tsv")
        sources += src_rows
        sums += [ln for ln in (bdir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
                 if ln and not ln.endswith("  cases.tsv")]
        per_target: dict[str, dict[str, dict[str, object]]] = {}
        commands = {
            "native": [str(golden_check), str(bdir), "--json", str(bdir / "native.json")],
            "wasm": ["node", str(js), str(wasm), str(bdir), "--json", str(bdir / "wasm.json")],
        }
        for target in targets:
            cmd = commands[target]
            res = run(cmd)
            rep_path = bdir / f"{target}.json"
            if res.returncode not in (0, 1) or not rep_path.exists():
                sys.stdout.write(res.stdout[-4000:])
                sys.stderr.write(res.stderr[-4000:])
                raise SystemExit(f"{target} checker failed for {bdir.name} (exit {res.returncode})")
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            per_target[target] = {c["case_id"]: c for c in rep["cases"]}
        for s in src_rows:
            cid = s["case_id"]
            q = json.loads((bdir / cid / "05_quantify.json").read_text(encoding="utf-8"))
            qc = json.loads((bdir / cid / "06_qc_flags.json").read_text(encoding="utf-8"))
            meta = json.loads((bdir / cid / "case.json").read_text(encoding="utf-8"))
            row: dict[str, object] = {
                "case_id": cid, "sha256": s["sha256"], "src_w": s["w"], "src_h": s["h"],
                "exif_orientation": s["exif_orientation"],
                "work_w": meta["work_hw"][1], "work_h": meta["work_hw"][0],
                "status": q["status"], "leaf_px": q["leaf_px"], "lesion_px": q["lesion_px"],
                "ratio_pct": q["ratio_pct"], "grade": q["grade"], "qc_flags": ",".join(qc),
                "otsu_eta": meta["lesion"]["otsu_eta"], "gate_zeroed": meta["lesion"]["gate_zeroed"],
            }
            for target in targets:
                c = per_target[target].get(cid)
                stages = c["stages"] if c else ["MISSING"] * 7
                for name, st in zip(STAGES, stages, strict=True):
                    if st != "PASS":
                        fails[target][name] += 1
                row[target] = "".join("." if st == "PASS" else "X" for st in stages)
                detail = str((c or {}).get("detail", "") or "")
                row[f"{target}_detail"] = " ".join(detail.splitlines()).replace("\t", " ")
            cases.append(row)
        if not a.keep:
            shutil.rmtree(bdir)
        print(f"batch {start}: {len(src_rows)} photos, total {len(cases)}/{n}", flush=True)

    cols = list(cases[0].keys())
    (work / "photo_parity_cases.tsv").write_text(
        "\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in cases),
        encoding="utf-8", newline="\n")
    sums_text = "\n".join(sums) + "\n"
    (work / "golden_SHA256SUMS.txt").write_text(sums_text, encoding="utf-8", newline="\n")
    input_list = "".join(f"{s['sha256']}  {s['relpath']}\n" for s in sources)
    n_fail = {t: sum(v.values()) for t, v in fails.items()}
    summary: dict[str, object] = {
        "ok": all(v == 0 for v in n_fail.values()) and all_consistent and len(cases) == n,
        "n_photos": len(cases),
        "n_stage_checks_per_target": len(cases) * 7,
        "n_fail": n_fail,
        "fail_by_stage": fails,
        "targets": targets,
        "cases_all_pass": sum(1 for r in cases if all(r[t] == "......." for t in targets)),
        "python_records_consistent": all_consistent,
        "input_list_sha256": hashlib.sha256(input_list.encode()).hexdigest(),
        "golden_aggregate_sha256": hashlib.sha256(sums_text.encode()).hexdigest(),
        "golden_files": len(sums),
        "wasm_sha256": hashlib.sha256(wasm.read_bytes()).hexdigest() if "wasm" in targets else None,
        "python_env": env,
        "status_counts": {k: sum(1 for r in cases if r["status"] == k) for k in sorted({str(r["status"]) for r in cases})},
    }
    if a.inventory:
        summary["inventory"] = _inventory_check(a.inventory, sources)
        summary["ok"] = bool(summary["ok"]) and bool(summary["inventory"]["match"])
    (work / "photo_parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

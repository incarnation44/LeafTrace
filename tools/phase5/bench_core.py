"""Speed of the Python core on fixed synthetic inputs, plus the inputs for the Rust/WASM bench.

Writes <out>/<name>.u8 (raw RGB) and <out>/inputs.tsv, then times the Python reference:
- ``int_area``: resize_area_int to the 1024 work size only (3024x4032 phone-photo size)
- ``analyze``: analyze_rgb_array end to end (analyze_ms = stages 2..6, resize excluded)

Usage (repository root):
    uv run python -m tools.phase5.bench_core --out <dir> [--warmup 3] [--repeats 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from tools.synth.ds11_golden import build_ds11_cases

SEED = 20261205


def make_inputs() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    base = {c.case_id: c.rgb for c in build_ds11_cases() if c.category == "base"}
    out = {}
    for name, cid, (w, h) in (
        ("photo_3024x4032", "base_05_g3_single", (3024, 4032)),
        ("work_1024x768", "base_04_g2_single", (1024, 768)),
        ("work_256x256", "base_05_g3_single", (256, 256)),
    ):
        img = cv2.resize(base[cid], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)
        img += rng.normal(0.0, 4.0, img.shape)
        out[name] = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return out


def pct(v: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(v), q))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    profile = load_profile()
    inputs = make_inputs()
    rows = []
    tsv = "name\th\tw\n"
    for name, rgb in inputs.items():
        (a.out / f"{name}.u8").write_bytes(rgb.tobytes())
        h, w = rgb.shape[:2]
        tsv += f"{name}\t{h}\t{w}\n"
        tw, th = work_size(w, h)
        if (tw, th) != (w, h):
            times = []
            for i in range(a.warmup + a.repeats):
                t0 = time.perf_counter()
                small = resize_area_int(rgb, tw, th)
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= a.warmup:
                    times.append(dt)
            rows.append({"input": name, "op": "int_area", "p50_ms": pct(times, 50), "p95_ms": pct(times, 95),
                         "mean_ms": float(np.mean(times)), "n": len(times),
                         "out_sha256": hashlib.sha256(small.tobytes()).hexdigest()})
        times = []
        for i in range(a.warmup + a.repeats):
            res = analyze_rgb_array(rgb, profile, file_path=f"bench://{name}.png", run_id="bench")
            if i >= a.warmup:
                times.append(res.analyze_ms)
        rec = res.to_record_dict()
        rows.append({"input": name, "op": "analyze", "p50_ms": pct(times, 50), "p95_ms": pct(times, 95),
                     "mean_ms": float(np.mean(times)), "n": len(times),
                     "record_key": {k: rec[k] for k in ("work_w", "work_h", "leaf_px", "lesion_px", "ratio_pct", "qc_flags")}})
    (a.out / "inputs.tsv").write_text(tsv, encoding="utf-8", newline="\n")
    report = {"engine": "python", "python": platform.python_version(), "numpy": np.__version__,
              "opencv": cv2.__version__, "platform": f"{platform.system()} {platform.machine()}", "rows": rows}
    (a.out / "bench_python.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

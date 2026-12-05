"""How often each atan2 is the correctly rounded value (mpmath, 200-bit reference).

Compares the Rust deterministic atan2 (`rust/lt_check` binary `atan2_eval`), the host libm
`f64::atan2`, and numpy `arctan2` on the hue-angle input range of the core
(a* in [-80, 80] and near 0, b* clamped to >= 2).

Usage (repository root, after `cargo build --release` in rust/):
    uv run --with mpmath python -m tools.phase5.check_atan2_cr [--n 20000]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXE = REPO / "rust" / "target" / "release" / ("atan2_eval.exe" if sys.platform == "win32" else "atan2_eval")


def main(argv: list[str] | None = None) -> int:
    import mpmath

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    a = ap.parse_args(argv)
    mpmath.mp.prec = 200
    rng = np.random.default_rng(1)
    half = a.n // 2
    ys = np.concatenate([rng.uniform(-80, 80, half), rng.normal(0, 3, a.n - half)])
    xs = np.maximum(np.concatenate([rng.uniform(-80, 80, half), rng.normal(0, 3, a.n - half)]), 2.0)
    pairs = np.stack([ys, xs], 1).astype("<f8")
    out = subprocess.run([str(EXE)], input=pairs.tobytes(), capture_output=True, check=True).stdout
    res = np.frombuffer(out, "<f8").reshape(-1, 2)
    ref = np.array([float(mpmath.atan2(mpmath.mpf(float(y)), mpmath.mpf(float(x)))) for y, x in zip(ys, xs, strict=True)])
    report = {
        "n": int(a.n),
        "rust_deterministic_not_correctly_rounded": int((res[:, 0] != ref).sum()),
        "host_libm_not_correctly_rounded": int((res[:, 1] != ref).sum()),
        "numpy_arctan2_not_correctly_rounded": int((np.arctan2(ys, xs) != ref).sum()),
        "numpy": np.__version__,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

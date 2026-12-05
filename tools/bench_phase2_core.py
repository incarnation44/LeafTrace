"""Compare int_area and det_lab against OpenCV and Pillow baselines for ADR evidence."""
from __future__ import annotations

import json
import time

import cv2
import numpy as np
from PIL import Image
from skimage import color as skcolor

from leaftrace.core.det_lab import cbrt4, rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.paths import data_root


def benchmark_lab() -> dict[str, object]:
    """Compare det_lab, OpenCV uint8 Lab, and OpenCV float32 Lab against scikit-image."""
    axis = np.round(np.linspace(0, 255, 32)).astype(np.uint8)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 1, 3)

    ref = skcolor.rgb2lab(grid).astype(np.float64)

    cv_u8_raw = cv2.cvtColor(grid, cv2.COLOR_RGB2LAB).astype(np.float64)
    cv_u8 = np.stack(
        [cv_u8_raw[..., 0] * 100.0 / 255.0, cv_u8_raw[..., 1] - 128.0, cv_u8_raw[..., 2] - 128.0],
        axis=-1,
    )
    cv_f32 = cv2.cvtColor(grid.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).astype(np.float64)
    det = rgb_to_lab(grid)

    def _err(pred: np.ndarray) -> dict[str, float]:
        diff = np.abs(pred - ref)
        return {
            "max_abs": round(float(diff.max()), 6),
            "max_L": round(float(diff[..., 0].max()), 6),
            "max_a": round(float(diff[..., 1].max()), 6),
            "max_b": round(float(diff[..., 2].max()), 6),
            "mean_abs": round(float(diff.mean()), 6),
        }

    x_probe = np.linspace(1e-6, 2.0, 100_000, dtype=np.float64)
    cbrt_err = float(np.abs(cbrt4(x_probe) - np.cbrt(x_probe)).max())

    return {
        "colors_tested": int(grid.shape[0]),
        "cbrt4_max_abs_err": float(f"{cbrt_err:.3e}"),
        "opencv_uint8": _err(cv_u8),
        "opencv_float32": _err(cv_f32),
        "det_lab_f64": _err(det),
    }


def benchmark_resize() -> dict[str, object]:
    """Measure OpenCV INTER_AREA vs Pillow BOX mismatch and int_area runtime."""
    rng = np.random.default_rng(20261127)
    synth = rng.integers(0, 256, size=(777, 1025, 3), dtype=np.uint8)
    tw, th = work_size(1025, 777)

    cv_syn = cv2.resize(synth, (tw, th), interpolation=cv2.INTER_AREA)
    pil_syn = np.asarray(Image.fromarray(synth).resize((tw, th), Image.Resampling.BOX))
    t0 = time.perf_counter()
    int_syn = resize_area_int(synth, tw, th)
    syn_ms = (time.perf_counter() - t0) * 1000.0

    syn_diff = np.abs(cv_syn.astype(np.int32) - pil_syn.astype(np.int32))
    syn_mismatch_px = int((syn_diff.max(axis=-1) > 0).sum())
    total_syn_px = int(tw * th)

    result: dict[str, object] = {
        "synthetic_777x1025_to_work": {
            "target_size": [tw, th],
            "cv_vs_pil_mismatch_pixels": syn_mismatch_px,
            "cv_vs_pil_mismatch_pct": round(100.0 * syn_mismatch_px / total_syn_px, 2),
            "cv_vs_pil_max_channel_diff": int(syn_diff.max()),
            "int_area_ms": round(syn_ms, 2),
            "int_area_shape": list(int_syn.shape),
        }
    }

    ds19_root = data_root() / "raw" / "ds19_paper_bg"
    sample_paths = sorted(ds19_root.rglob("*.jpg")) if ds19_root.is_dir() else []
    if sample_paths:
        first = sample_paths[0]
        bgr = cv2.imdecode(np.fromfile(str(first), dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_h, src_w = rgb.shape[:2]
        rw, rh = work_size(src_w, src_h)

        cv_real = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
        pil_real = np.asarray(Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BOX))
        t1 = time.perf_counter()
        int_real = resize_area_int(rgb, rw, rh)
        real_ms = (time.perf_counter() - t1) * 1000.0

        real_diff = np.abs(cv_real.astype(np.int32) - pil_real.astype(np.int32))
        real_mismatch_px = int((real_diff.max(axis=-1) > 0).sum())
        result["ds19_real_sample"] = {
            "relpath": first.relative_to(ds19_root).as_posix(),
            "src_size": [src_w, src_h],
            "target_size": [rw, rh],
            "cv_vs_pil_mismatch_pixels": real_mismatch_px,
            "cv_vs_pil_mismatch_pct": round(100.0 * real_mismatch_px / (rw * rh), 2),
            "cv_vs_pil_max_channel_diff": int(real_diff.max()),
            "int_area_ms": round(real_ms, 2),
            "int_area_shape": list(int_real.shape),
        }
    return result


def main() -> int:
    """Run comparison benchmarks and print JSON report."""
    report = {
        "lab_benchmark": benchmark_lab(),
        "resize_benchmark": benchmark_resize(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

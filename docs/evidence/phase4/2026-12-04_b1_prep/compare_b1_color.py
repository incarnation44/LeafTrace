"""Compare lesion-pixel colour and area between DS-18 package versions.

Read-only. Reads only package manifests/images/masks produced by
build_ds18_package.py. The real-photo reference is the 15 DS-16 rows that the
package itself places in split=train (ds16 devval rows and DS-17 val are not read).
Usage: python compare_b1_color.py <v1_package_dir> <b1_package_dir> <out.json>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def lab_std(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def read_pair(pkg: Path, row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(pkg / row["image"]), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(pkg / row["mask"]), cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mask


def stats(pkg: Path, rows: list[dict[str, str]]) -> dict[str, object]:
    pix = []
    ratios = []
    lesion_free = 0
    for row in rows:
        rgb, mask = read_pair(pkg, row)
        lesion = mask == 2
        leaf = mask > 0
        if not lesion.any():
            lesion_free += 1
            continue
        pix.append(lab_std(rgb)[lesion])
        ratios.append(float(lesion.sum()) / float(max(1, leaf.sum())))
    v = np.concatenate(pix) if pix else np.zeros((0, 3), np.float32)
    return {
        "n_images": len(rows),
        "n_with_lesion": len(ratios),
        "n_lesion_free": lesion_free,
        "lesion_px": int(v.shape[0]),
        "Lab_mean": [round(float(x), 2) for x in v.mean(0)],
        "Lab_std": [round(float(x), 2) for x in v.std(0)],
        "L_lt35_frac": round(float((v[:, 0] < 35).mean()), 4),
        "a_lt0_frac": round(float((v[:, 1] < 0).mean()), 4),
        "a_lt_minus15_frac": round(float((v[:, 1] < -15).mean()), 4),
        "yellowish_frac": round(float(((v[:, 2] > 25) & (v[:, 1] < 12)).mean()), 4),
        "L_quantiles_10_50_90": [round(float(x), 2) for x in np.percentile(v[:, 0], [10, 50, 90])],
        "a_quantiles_10_50_90": [round(float(x), 2) for x in np.percentile(v[:, 1], [10, 50, 90])],
        "lesion_area_ratio_mean_pct": round(100.0 * float(np.mean(ratios)), 3) if ratios else 0.0,
        "lesion_area_ratio_median_pct": round(100.0 * float(np.median(ratios)), 3) if ratios else 0.0,
    }


def manifest(pkg: Path) -> list[dict[str, str]]:
    with (pkg / "manifest.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert all(r["split"] in ("train", "devval") for r in rows)
    return rows


def main() -> int:
    v1_pkg, b1_pkg, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    v1_rows, b1_rows = manifest(v1_pkg), manifest(b1_pkg)
    ref_rows = [r for r in b1_rows if r["source_type"] == "ds16" and r["split"] == "train"]
    v1_ref = sorted(r["source_sha256"] for r in v1_rows if r["source_type"] == "ds16" and r["split"] == "train")
    assert v1_ref == sorted(r["source_sha256"] for r in ref_rows), "DS-16 train partition differs"

    def synth(rows: list[dict[str, str]], split: str | None) -> list[dict[str, str]]:
        return [r for r in rows if r["source_type"] == "ds18_diseased" and (split is None or r["split"] == split)]

    def healthy(pkg: Path, rows: list[dict[str, str]]) -> dict[str, int]:
        hr = [r for r in rows if r["source_type"] == "ds18_healthy"]
        bad = sum(int((read_pair(pkg, r)[1] == 2).any()) for r in hr)
        return {"n": len(hr), "with_lesion_px": bad}

    out = {
        "colour_space": "OpenCV sRGB->Lab, L*=L*100/255, a*,b* = value-128 (same as ADR-006 diagnosis)",
        "pooling": "all lesion-class pixels pooled across images; area ratio = lesion px / leaf px per image",
        "ds16_train15_gt": stats(b1_pkg, ref_rows),
        "v1_ds18_diseased_all": stats(v1_pkg, synth(v1_rows, None)),
        "b1_ds18_diseased_all": stats(b1_pkg, synth(b1_rows, None)),
        "v1_ds18_diseased_train": stats(v1_pkg, synth(v1_rows, "train")),
        "b1_ds18_diseased_train": stats(b1_pkg, synth(b1_rows, "train")),
        "v1_ds18_healthy": healthy(v1_pkg, v1_rows),
        "b1_ds18_healthy": healthy(b1_pkg, b1_rows),
    }
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

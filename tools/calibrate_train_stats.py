"""Calibrate profiles/tomato_v1.json strictly on split_v1 train and compare leaf methods."""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from leaftrace.constants import SEED
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import LEAF_METHODS, segment_leaf
from leaftrace.core.qc import background_lab_std_sum, laplacian_variance_256
from leaftrace.paths import data_root, work_root

SPLIT_DEV_CSV = work_root() / "phase1" / "split_v1_dev.csv"
RAW_COLOR_DIR = data_root() / "raw" / "ds01_plantvillage" / "color"
RAW_SEG_DIR = data_root() / "raw" / "ds01_plantvillage" / "segmented"


def _dice(pred: np.ndarray, truth: np.ndarray) -> float:
    inter = int(np.sum(pred & truth))
    total = int(np.sum(pred) + np.sum(truth))
    return 1.0 if total == 0 else (2.0 * inter) / float(total)


def _load_train_rows() -> list[dict[str, str]]:
    with SPLIT_DEV_CSV.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    train_rows = [r for r in rows if r["split"] == "train" and r["seg_relpath"]]
    if any(r["split"] == "test" for r in rows):
        raise AssertionError("split_v1_dev.csv must never contain test split rows")
    return train_rows


def calibrate_profile(train_rows: list[dict[str, str]], out_path: Path) -> dict[str, object]:
    """Compute healthy Lab statistics and QC bounds solely from train split."""
    healthy = sorted([r for r in train_rows if r["class"] == "Tomato___healthy"], key=lambda r: r["relpath"])
    rng = random.Random(SEED)
    rng.shuffle(healthy)
    chosen = healthy[:400]

    ab_samples: list[np.ndarray] = []
    dh_samples: list[np.ndarray] = []
    lap_vars: list[float] = []
    bg_stds: list[float] = []

    ek2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sample_rng = np.random.default_rng(SEED)
    for row in chosen:
        rgb = load_image_srgb(RAW_COLOR_DIR / row["relpath"]).rgb
        seg = load_image_srgb(RAW_SEG_DIR / row["seg_relpath"]).rgb
        leaf_mask = np.max(seg, axis=-1) > 10
        if int(np.sum(leaf_mask)) < 100:
            continue
        lab = rgb_to_lab(rgb)
        lap_vars.append(laplacian_variance_256(rgb))
        bg_stds.append(background_lab_std_sum(lab, leaf_mask))

        pts = lab[leaf_mask][:, 1:3]
        if len(pts) > 500:
            idx = sample_rng.choice(len(pts), size=500, replace=False)
            pts = pts[idx]
        ab_samples.append(pts)

        # Calibrate relative hue shift on border_mad16 interior pixels (same detector used at inference).
        bm_mask = segment_leaf(rgb, lab, method="border_mad16").mask
        if int(np.sum(bm_mask)) >= 100:
            inter = cv2.erode(bm_mask.astype(np.uint8), ek2) > 0
            chroma = np.hypot(lab[..., 1], lab[..., 2])
            hue_ang = np.degrees(np.arctan2(lab[..., 1], np.maximum(lab[..., 2], 2.0)))
            ref_hue = float(np.percentile(hue_ang[bm_mask], 25))
            valid_dh = inter & (lab[..., 0] >= 18.0) & (lab[..., 0] <= 90.0) & (chroma >= 8.0)
            if np.any(valid_dh):
                dh_vals = (hue_ang - ref_hue)[valid_dh]
                if len(dh_vals) > 800:
                    idx_h = sample_rng.choice(len(dh_vals), size=800, replace=False)
                    dh_vals = dh_vals[idx_h]
                dh_samples.append(dh_vals)

    all_ab = np.concatenate(ab_samples, axis=0)
    mu = np.mean(all_ab, axis=0)
    cov = np.cov(all_ab, rowvar=False)
    inv_cov = np.linalg.inv(cov)
    diff = all_ab - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    quantiles = [98.0, 99.0, 99.5, 99.9, 99.97]
    ladder = [round(float(np.percentile(d2, q)), 4) for q in quantiles]
    all_dh = np.concatenate(dh_samples, axis=0)
    hue_ladder = [round(float(np.percentile(all_dh, q)), 4) for q in quantiles]

    profile_data: dict[str, object] = {
        "version": "tomato_v1",
        "calibrated_from": f"train_healthy_{len(ab_samples)}_leaves",
        "leaf_method": "border_mad16",
        "lesion_mode": "hue_hysteresis",
        "healthy_mu_a": round(float(mu[0]), 6),
        "healthy_mu_b": round(float(mu[1]), 6),
        "healthy_cov_aa": round(float(cov[0, 0]), 6),
        "healthy_cov_ab": round(float(cov[0, 1]), 6),
        "healthy_cov_bb": round(float(cov[1, 1]), 6),
        "d2_quantiles": quantiles,
        "d2_ladder": ladder,
        "hue_ladder": hue_ladder,
        "q_index": 3,
        "morph_kernel": 3,
        "gate_ratio_max": 0.005,
        "gate_eta_min": 0.45,
        "blur_laplacian_p01": round(float(np.percentile(lap_vars, 1)), 4),
        "bg_lab_std_p99": round(float(np.percentile(bg_stds, 99)), 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return profile_data


def _synthetic_edge_lesion_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic leaf on gray paper with a brown lesion touching the upper-right leaf edge."""
    h, w = 256, 256
    rgb = np.full((h, w, 3), (205, 205, 200), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    leaf = ((xx - 128) ** 2) / (72.0**2) + ((yy - 128) ** 2) / (88.0**2) <= 1.0
    rgb[leaf] = (62, 138, 52)
    edge_lesion = leaf & (((xx - 178) ** 2 + (yy - 88) ** 2) <= 22.0**2)
    rgb[edge_lesion] = (145, 92, 46)
    return rgb, leaf, edge_lesion


def compare_leaf_methods(train_rows: list[dict[str, str]]) -> dict[str, object]:
    """Compare ExG-ExR, Lab chroma Otsu, and 16-cell MAD border on train leaves and edge lesion."""
    by_cls: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in train_rows:
        by_cls[row["class"]].append(row)

    rng = random.Random(SEED + 1)
    sample_rows: list[dict[str, str]] = []
    for cls in sorted(by_cls):
        pool = sorted(by_cls[cls], key=lambda r: r["relpath"])
        rng.shuffle(pool)
        sample_rows.extend(pool[:20])

    dice_scores: dict[str, list[float]] = {m: [] for m in LEAF_METHODS}
    fallbacks = 0
    for row in sample_rows:
        rgb = load_image_srgb(RAW_COLOR_DIR / row["relpath"]).rgb
        seg = load_image_srgb(RAW_SEG_DIR / row["seg_relpath"]).rgb
        truth = np.max(seg, axis=-1) > 10
        lab = rgb_to_lab(rgb)
        for method in LEAF_METHODS:
            res = segment_leaf(rgb, lab, method=method)
            dice_scores[method].append(_dice(res.mask, truth))
            if method == "border_mad16" and res.fallback_used:
                fallbacks += 1

    edge_rgb, edge_leaf, edge_lesion = _synthetic_edge_lesion_case()
    edge_lab = rgb_to_lab(edge_rgb)
    edge_metrics: dict[str, dict[str, float]] = {}
    for method in LEAF_METHODS:
        res = segment_leaf(edge_rgb, edge_lab, method=method)
        recall = float(np.sum(res.mask & edge_lesion)) / float(np.sum(edge_lesion))
        edge_metrics[method] = {
            "leaf_dice": round(_dice(res.mask, edge_leaf), 4),
            "edge_lesion_recall": round(recall, 4),
        }

    return {
        "train_sample_count": len(sample_rows),
        "border_mad16_fallbacks": fallbacks,
        "train_mean_leaf_dice": {
            m: round(float(np.mean(scores)), 4) for m, scores in dice_scores.items()
        },
        "synthetic_edge_brown_lesion": edge_metrics,
    }


def main() -> int:
    """Run train-only calibration and candidate comparison."""
    repo_root = Path(__file__).resolve().parents[1]
    train_rows = _load_train_rows()
    profile = calibrate_profile(train_rows, repo_root / "profiles" / "tomato_v1.json")
    comparison = compare_leaf_methods(train_rows)
    print(json.dumps({"profile": profile, "leaf_comparison": comparison}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Simple non-learning reference baselines for LeafTrace lesion quantification."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BaselinePrediction:
    """Baseline lesion mask and predicted area percentage."""

    lesion_mask: np.ndarray
    ratio_pct: float
    method: str


def always_zero_ratio(leaf_mask: np.ndarray) -> BaselinePrediction:
    """Baseline 1: predict zero lesion pixels and 0.0% ratio."""
    leaf = np.asarray(leaf_mask, dtype=bool)
    return BaselinePrediction(
        lesion_mask=np.zeros(leaf.shape, dtype=bool),
        ratio_pct=0.0,
        method="always_zero",
    )


def fixed_mean_ratio(leaf_mask: np.ndarray, mean_ratio_pct: float) -> BaselinePrediction:
    """Baseline 2: predict a constant dataset mean lesion ratio with an empty spatial mask."""
    if not (0.0 <= mean_ratio_pct <= 100.0):
        raise ValueError(f"mean_ratio_pct must be in [0, 100], got {mean_ratio_pct}")
    leaf = np.asarray(leaf_mask, dtype=bool)
    return BaselinePrediction(
        lesion_mask=np.zeros(leaf.shape, dtype=bool),
        ratio_pct=float(mean_ratio_pct),
        method="fixed_mean",
    )


def _otsu_threshold_256(values: np.ndarray) -> float:
    """Compute 256-bin Otsu threshold over a 1D float array in original value units."""
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax <= vmin:
        return vmax

    scaled = (values - vmin) / (vmax - vmin) * 255.0
    bins = np.clip(np.floor(scaled).astype(np.int32), 0, 255)
    hist = np.bincount(bins, minlength=256).astype(np.float64)
    prob = hist / float(values.size)

    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]

    denom = omega[:-1] * (1.0 - omega[:-1])
    valid = denom > 1e-12
    sigma_b2 = np.full(255, -1.0, dtype=np.float64)
    sigma_b2[valid] = ((mu_total * omega[:-1][valid] - mu[:-1][valid]) ** 2) / denom[valid]

    best_bin = int(np.argmax(sigma_b2))
    return vmin + ((float(best_bin) + 0.5) / 255.0) * (vmax - vmin)


def a_star_otsu_lesion(lab: np.ndarray, leaf_mask: np.ndarray) -> BaselinePrediction:
    """Baseline 3: 256-bin Otsu threshold on Lab a* inside leaf_mask (higher a* = lesion)."""
    leaf = np.asarray(leaf_mask, dtype=bool)
    if lab.ndim != 3 or lab.shape[:2] != leaf.shape or lab.shape[2] != 3:
        raise ValueError(f"Incompatible shapes: lab {lab.shape} vs leaf_mask {leaf.shape}")

    leaf_px = int(np.sum(leaf))
    if leaf_px == 0:
        return BaselinePrediction(
            lesion_mask=np.zeros(leaf.shape, dtype=bool),
            ratio_pct=0.0,
            method="a_star_otsu",
        )

    a_channel = np.asarray(lab[..., 1], dtype=np.float64)
    a_vals = a_channel[leaf]
    if a_vals.size < 2 or float(a_vals.max()) <= float(a_vals.min()):
        return BaselinePrediction(
            lesion_mask=np.zeros(leaf.shape, dtype=bool),
            ratio_pct=0.0,
            method="a_star_otsu",
        )

    thr_a = _otsu_threshold_256(a_vals)
    lesion_mask = leaf & (a_channel > thr_a)
    ratio_pct = 100.0 * float(np.sum(lesion_mask)) / float(leaf_px)
    return BaselinePrediction(
        lesion_mask=lesion_mask,
        ratio_pct=ratio_pct,
        method="a_star_otsu",
    )

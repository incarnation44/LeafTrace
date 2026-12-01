"""Rule-based lesion detection using calibrated Lab Mahalanobis distance and Otsu eta gate."""
from __future__ import annotations

import cv2
import numpy as np

from leaftrace.constants import MIN_LESION_PX_256
from leaftrace.core.types import LesionResult, RuleProfile


def mahalanobis_d2(lab: np.ndarray, profile: RuleProfile) -> np.ndarray:
    """Compute squared 2D (a*, b*) Mahalanobis distance from the healthy train distribution."""
    aa = profile.healthy_cov_aa
    ab = profile.healthy_cov_ab
    bb = profile.healthy_cov_bb
    det = aa * bb - ab * ab
    if det <= 1e-9:
        aa += 1e-3
        bb += 1e-3
        det = aa * bb - ab * ab
    inv_aa = bb / det
    inv_ab = -ab / det
    inv_bb = aa / det
    da = lab[..., 1] - profile.healthy_mu_a
    db = lab[..., 2] - profile.healthy_mu_b
    return inv_aa * da * da + 2.0 * inv_ab * da * db + inv_bb * db * db


def _clean_mask(mask: np.ndarray, kernel_size: int, min_px: int) -> np.ndarray:
    """Apply optional morphological opening/closing and drop connected components < min_px."""
    work = mask.astype(np.uint8)
    if kernel_size > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, k)
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k)
    if not np.any(work):
        return np.zeros(mask.shape, dtype=bool)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    if num_labels <= 1:
        return np.zeros(mask.shape, dtype=bool)
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def _otsu_separability_eta(values: np.ndarray) -> float:
    """Compute 256-bin Otsu between-class variance ratio eta in [0, 1]."""
    if values.size < 4:
        return 0.0
    total_var = float(np.var(values))
    if total_var <= 1e-12:
        return 0.0
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax <= vmin:
        return 0.0
    bins = np.clip(((values - vmin) / (vmax - vmin) * 255.0).astype(np.int32), 0, 255)
    hist = np.bincount(bins, minlength=256).astype(np.float64)
    prob = hist / float(values.size)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]
    bin_var = float(np.sum(((np.arange(256, dtype=np.float64) - mu_total) ** 2) * prob))
    if bin_var <= 1e-12:
        return 0.0
    return float(sigma_b2.max() / bin_var)


def detect_lesions(
    lab: np.ndarray,
    leaf_mask: np.ndarray,
    profile: RuleProfile,
) -> LesionResult:
    """Detect 3-tier nested lesion masks (lo <= mid <= hi <= leaf) and apply unimodal gate."""
    h, w = leaf_mask.shape
    leaf_px = int(np.sum(leaf_mask))
    empty = np.zeros((h, w), dtype=bool)
    if leaf_px == 0:
        return LesionResult(
            mask_lo=empty,
            mask_mid=empty,
            mask_hi=empty,
            specular_ratio=0.0,
            otsu_eta=0.0,
            gate_zeroed=False,
        )

    chroma = np.hypot(lab[..., 1], lab[..., 2])
    specular = (lab[..., 0] > 90.0) & (chroma < 10.0)
    specular_ratio = float(np.sum(specular & leaf_mask)) / float(leaf_px)

    d2 = mahalanobis_d2(lab, profile)
    da = lab[..., 1] - profile.healthy_mu_a
    db = lab[..., 2] - profile.healthy_mu_b
    not_greener = (da > 0.0) | (db > 0.0)
    eligible = leaf_mask & (~specular) & not_greener

    q_idx = max(0, min(len(profile.d2_ladder) - 1, profile.q_index))
    thr_hi = float(profile.d2_ladder[max(0, q_idx - 1)])
    thr_mid = float(profile.d2_ladder[q_idx])
    thr_lo = float(profile.d2_ladder[min(len(profile.d2_ladder) - 1, q_idx + 1)])

    min_px = max(1, round(MIN_LESION_PX_256 * ((max(h, w) / 256.0) ** 2)))
    raw_hi = _clean_mask(eligible & (d2 >= thr_hi), profile.morph_kernel, min_px) & leaf_mask
    raw_mid = _clean_mask(eligible & (d2 >= thr_mid), profile.morph_kernel, min_px) & raw_hi
    raw_lo = _clean_mask(eligible & (d2 >= thr_lo), profile.morph_kernel, min_px) & raw_mid

    mid_ratio = float(np.sum(raw_mid)) / float(leaf_px)
    eligible_vals = np.minimum(d2[eligible], float(profile.d2_ladder[-1]) * 2.0)
    eta = _otsu_separability_eta(eligible_vals)

    gate_zeroed = False
    if 0.0 < mid_ratio < profile.gate_ratio_max and eta < profile.gate_eta_min:
        raw_lo = np.zeros((h, w), dtype=bool)
        raw_mid = np.zeros((h, w), dtype=bool)
        raw_hi = np.zeros((h, w), dtype=bool)
        gate_zeroed = True

    return LesionResult(
        mask_lo=raw_lo,
        mask_mid=raw_mid,
        mask_hi=raw_hi,
        specular_ratio=specular_ratio,
        otsu_eta=eta,
        gate_zeroed=gate_zeroed,
    )

"""Deterministic quantification of leaf area, lesion ratio bounds, counts, and internal grades."""
from __future__ import annotations

import cv2
import numpy as np

from leaftrace.constants import MIN_LEAF_AREA_RATIO
from leaftrace.core.types import QuantifyResult, grade_from_ratio


def quantify_masks(
    leaf_mask: np.ndarray,
    mask_lo: np.ndarray,
    mask_mid: np.ndarray,
    mask_hi: np.ndarray,
) -> QuantifyResult:
    """Compute continuous float64 area percentages and lesion component count."""
    h, w = leaf_mask.shape
    leaf_px = int(np.sum(leaf_mask))
    if leaf_px == 0 or float(leaf_px) < MIN_LEAF_AREA_RATIO * float(h * w):
        return QuantifyResult(
            status="no_leaf",
            leaf_px=leaf_px,
            lesion_px=0,
            ratio_pct=None,
            ratio_lo=None,
            ratio_hi=None,
            lesion_count=0,
            grade=None,
            grade_ambig=False,
        )

    eff_hi = mask_hi & leaf_mask
    eff_mid = mask_mid & eff_hi
    eff_lo = mask_lo & eff_mid

    px_lo = int(np.sum(eff_lo))
    px_mid = int(np.sum(eff_mid))
    px_hi = int(np.sum(eff_hi))

    ratio_lo = round(100.0 * float(px_lo) / float(leaf_px), 6)
    ratio_mid = round(100.0 * float(px_mid) / float(leaf_px), 6)
    ratio_hi = round(100.0 * float(px_hi) / float(leaf_px), 6)

    num_labels, _ = cv2.connectedComponents(eff_mid.astype(np.uint8), connectivity=8)
    lesion_count = max(0, int(num_labels) - 1)

    grade_mid = grade_from_ratio(ratio_mid)
    grade_lo = grade_from_ratio(ratio_lo)
    grade_hi = grade_from_ratio(ratio_hi)

    return QuantifyResult(
        status="ok",
        leaf_px=leaf_px,
        lesion_px=px_mid,
        ratio_pct=ratio_mid,
        ratio_lo=ratio_lo,
        ratio_hi=ratio_hi,
        lesion_count=lesion_count,
        grade=grade_mid,
        grade_ambig=(grade_lo != grade_hi),
    )

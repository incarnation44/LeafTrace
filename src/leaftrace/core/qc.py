"""Nine quality-control and out-of-domain warning flags (qc_flags)."""
from __future__ import annotations

import cv2
import numpy as np

from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.types import (
    LeafSegResult,
    LesionResult,
    QuantifyResult,
    RuleProfile,
)


def laplacian_variance_256(rgb: np.ndarray) -> float:
    """Compute gray Laplacian variance after resizing long side to <=256 px."""
    h, w = rgb.shape[:2]
    tw, th = work_size(w, h, limit=256)
    small = resize_area_int(rgb, tw, th)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def background_lab_std_sum(lab: np.ndarray, leaf_mask: np.ndarray) -> float:
    """Compute sum of L*, a*, b* standard deviations outside a 5px dilated leaf mask."""
    if not np.any(leaf_mask):
        return float(np.std(lab.reshape(-1, 3), axis=0).sum())
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dilated = cv2.dilate(leaf_mask.astype(np.uint8), kernel) > 0
    bg = ~dilated
    if int(np.sum(bg)) < 16:
        return 0.0
    return float(np.std(lab[bg], axis=0).sum())


def compute_qc_flags(
    rgb: np.ndarray,
    lab: np.ndarray,
    leaf_seg: LeafSegResult,
    lesion: LesionResult,
    quantify: QuantifyResult,
    profile: RuleProfile,
) -> tuple[str, ...]:
    """Evaluate all 9 documented QC flags in canonical constants.QC_FLAGS order."""
    flags: list[str] = []
    leaf_mask = leaf_seg.mask
    leaf_px = int(np.sum(leaf_mask))

    if laplacian_variance_256(rgb) < profile.blur_laplacian_p01:
        flags.append("BLUR")

    if leaf_px > 0:
        max_rgb = np.max(rgb, axis=-1)
        if float(np.sum((max_rgb >= 250) & leaf_mask)) / float(leaf_px) > 0.02:
            flags.append("OVEREXP")

        chroma_leaf = np.hypot(lab[..., 1], lab[..., 2])[leaf_mask]
        if float(np.median(chroma_leaf)) < 3.0:
            flags.append("LOW_CHROMA")

        if lesion.specular_ratio > 0.02:
            flags.append("SPECULAR")

    if leaf_seg.multi_leaf_count >= 2:
        flags.append("MULTI_LEAF")

    if background_lab_std_sum(lab, leaf_mask) > profile.bg_lab_std_p99:
        flags.append("BG_NONUNIFORM")

    if leaf_px > 0 and (
        np.any(leaf_mask[0, :])
        or np.any(leaf_mask[-1, :])
        or np.any(leaf_mask[:, 0])
        or np.any(leaf_mask[:, -1])
    ):
        flags.append("LEAF_TOUCHES_BORDER")

    if quantify.grade_ambig:
        flags.append("GRADE_AMBIG")

    if lesion.gate_zeroed:
        flags.append("GATE_ZEROED")

    return tuple(flags)

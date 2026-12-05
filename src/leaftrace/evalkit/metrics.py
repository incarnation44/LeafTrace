"""Mask validation and segmentation/quantification evaluation metrics for LeafTrace."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_ALLOWED_MASK_VALUES = {0, 128, 255}


@dataclass(frozen=True)
class MaskEvalResult:
    """Per-image evaluation metrics enforcing failure-in-denominator accounting."""

    leaf_dice: float
    lesion_dice: float | None
    gt_ratio_pct: float
    pred_ratio_pct: float | None
    ratio_abs_err_pp: float
    edge_lesion_recall: float | None
    failed: bool
    gt_leaf_injected: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize evaluation metrics to a plain JSON-friendly dictionary."""
        return asdict(self)


def load_manual_mask_012(path: str | Path) -> np.ndarray:
    """Load and validate an 8-bit grayscale manual mask ({0, 128, 255} -> {0, 1, 2}).

    Raises ValueError if:
    - the image is not 8-bit grayscale ('L'),
    - any pixel value is outside {0, 128, 255}, or
    - any lesion (255) 8-connected component is detached from healthy leaf (128).
    """
    mask_path = Path(path)
    with Image.open(mask_path) as img:
        if img.mode != "L":
            raise ValueError(
                f"Expected 8-bit grayscale ('L') mask, got mode '{img.mode}' in {mask_path}"
            )
        img.load()
        raw = np.asarray(img, dtype=np.uint8)

    unique_vals = {int(v) for v in np.unique(raw)}
    invalid = sorted(unique_vals - _ALLOWED_MASK_VALUES)
    if invalid:
        raise ValueError(
            f"Mask {mask_path} contains invalid pixel values {invalid}; "
            "allowed values are {0, 128, 255}"
        )

    lesion = raw == 255
    if np.any(lesion):
        healthy = raw == 128
        if not np.any(healthy):
            raise ValueError(
                f"Mask {mask_path} has lesion pixels (255) with no healthy leaf pixels (128)"
            )
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated_healthy = cv2.dilate(healthy.astype(np.uint8), kernel, iterations=1) > 0
        num_labels, labels = cv2.connectedComponents(lesion.astype(np.uint8), connectivity=8)
        for comp_id in range(1, num_labels):
            if not np.any((labels == comp_id) & dilated_healthy):
                raise ValueError(
                    f"Detached lesion component {comp_id} in {mask_path} "
                    "(not 8-adjacent to any healthy leaf pixel 128)"
                )

    out = np.zeros(raw.shape, dtype=np.uint8)
    out[raw == 128] = 1
    out[raw == 255] = 2
    return out


def binary_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary Dice similarity coefficient (both empty -> 1.0, one empty -> 0.0).

    The both-empty 1.0 is only meaningful for leaf masks. Lesion Dice must not
    reach this branch: :func:`evaluate_mask_pair` reports ``lesion_dice=None``
    for ground truths without lesion pixels instead of calling this.
    """
    pred_b = np.asarray(pred, dtype=bool)
    target_b = np.asarray(target, dtype=bool)
    if pred_b.shape != target_b.shape:
        raise ValueError(f"Shape mismatch: pred {pred_b.shape} vs target {target_b.shape}")
    pred_sum = int(np.sum(pred_b))
    target_sum = int(np.sum(target_b))
    if pred_sum == 0 and target_sum == 0:
        return 1.0
    if pred_sum == 0 or target_sum == 0:
        return 0.0
    inter = int(np.sum(pred_b & target_b))
    return (2.0 * float(inter)) / float(pred_sum + target_sum)


def edge_lesion_recall(
    pred_leaf: np.ndarray,
    gt_leaf: np.ndarray,
    gt_lesion: np.ndarray,
    border_px: int = 4,
) -> float | None:
    """Compute recall of ground-truth lesion pixels within border_px of gt_leaf outer edge.

    Returns None when gt_lesion has no pixels within the outer border band of gt_leaf.
    """
    if border_px <= 0:
        raise ValueError(f"border_px must be positive, got {border_px}")
    pred_b = np.asarray(pred_leaf, dtype=bool)
    leaf_b = np.asarray(gt_leaf, dtype=bool)
    lesion_b = np.asarray(gt_lesion, dtype=bool)
    if not (pred_b.shape == leaf_b.shape == lesion_b.shape):
        raise ValueError(
            f"Shape mismatch: pred_leaf {pred_b.shape}, gt_leaf {leaf_b.shape}, "
            f"gt_lesion {lesion_b.shape}"
        )

    if not np.any(leaf_b) or not np.any(lesion_b):
        return None

    ksize = 2 * border_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = (
        cv2.erode(
            leaf_b.astype(np.uint8),
            kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    border_band = leaf_b & (~eroded)
    edge_gt = lesion_b & border_band
    edge_gt_count = int(np.sum(edge_gt))
    if edge_gt_count == 0:
        return None
    recovered = int(np.sum(pred_b & edge_gt))
    return float(recovered) / float(edge_gt_count)


def evaluate_mask_pair(
    pred_leaf: np.ndarray | None,
    pred_lesion: np.ndarray,
    gt_012: np.ndarray,
    status: str = "ok",
    *,
    gt_leaf_injected: bool = False,
    border_px: int = 4,
) -> MaskEvalResult:
    """Evaluate predicted leaf and lesion masks against a {0, 1, 2} manual mask.

    Enforces failure-in-denominator accounting: when status != 'ok' or pred_leaf
    is empty while gt contains leaf pixels, leaf_dice=0.0, lesion_dice=0.0,
    ratio_abs_err_pp=100.0, and failed=True.

    lesion_dice is None when gt has no lesion pixels (failed or not). Dice is
    undefined there and an empty-vs-empty 1.0 would inflate the mean, so such
    images are left out of lesion Dice the same way ``score_predictions`` does
    in training. They still count in ratio error and healthy false positives.
    """
    gt = np.asarray(gt_012, dtype=np.uint8)
    gt_leaf = gt >= 1
    gt_lesion = gt == 2
    gt_leaf_px = int(np.sum(gt_leaf))
    gt_lesion_px = int(np.sum(gt_lesion))
    gt_ratio_pct = (100.0 * float(gt_lesion_px) / float(gt_leaf_px)) if gt_leaf_px > 0 else 0.0

    if gt_leaf_injected:
        eff_leaf = gt_leaf.copy()
    else:
        if pred_leaf is None:
            raise ValueError("pred_leaf cannot be None unless gt_leaf_injected=True")
        eff_leaf = np.asarray(pred_leaf, dtype=bool)

    lesion_raw = np.asarray(pred_lesion, dtype=bool)
    if eff_leaf.shape != gt.shape or lesion_raw.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: pred_leaf {eff_leaf.shape}, pred_lesion {lesion_raw.shape}, "
            f"gt {gt.shape}"
        )

    pred_leaf_px = int(np.sum(eff_leaf))
    has_gt_lesion = gt_lesion_px > 0
    failed = (status != "ok") or (gt_leaf_px > 0 and pred_leaf_px == 0)
    if failed:
        empty_edge = edge_lesion_recall(
            np.zeros_like(gt_leaf), gt_leaf, gt_lesion, border_px=border_px
        )
        return MaskEvalResult(
            leaf_dice=0.0,
            lesion_dice=0.0 if has_gt_lesion else None,
            gt_ratio_pct=gt_ratio_pct,
            pred_ratio_pct=None,
            ratio_abs_err_pp=100.0,
            edge_lesion_recall=empty_edge,
            failed=True,
            gt_leaf_injected=gt_leaf_injected,
        )

    eff_lesion = lesion_raw & eff_leaf
    leaf_dice = binary_dice(eff_leaf, gt_leaf)
    lesion_dice = binary_dice(eff_lesion, gt_lesion) if has_gt_lesion else None
    pred_ratio_pct = (
        100.0 * float(np.sum(eff_lesion)) / float(pred_leaf_px) if pred_leaf_px > 0 else 0.0
    )
    ratio_abs_err_pp = abs(pred_ratio_pct - gt_ratio_pct)
    edge_rec = edge_lesion_recall(eff_leaf, gt_leaf, gt_lesion, border_px=border_px)

    return MaskEvalResult(
        leaf_dice=leaf_dice,
        lesion_dice=lesion_dice,
        gt_ratio_pct=gt_ratio_pct,
        pred_ratio_pct=pred_ratio_pct,
        ratio_abs_err_pp=ratio_abs_err_pp,
        edge_lesion_recall=edge_rec,
        failed=False,
        gt_leaf_injected=gt_leaf_injected,
    )


def defined_lesion_dice(
    dices: Sequence[float | None],
    group_ids: Sequence[Hashable],
) -> tuple[list[float], list[Hashable]]:
    """Drop images whose lesion Dice is undefined (None) together with their group ids."""
    if len(dices) != len(group_ids):
        raise ValueError(f"Length mismatch: {len(dices)} dices vs {len(group_ids)} group ids")
    kept = [(float(d), g) for d, g in zip(dices, group_ids, strict=True) if d is not None]
    return [d for d, _ in kept], [g for _, g in kept]


def paired_defined_lesion_dice(
    dices_a: Sequence[float | None],
    dices_b: Sequence[float | None],
    group_ids: Sequence[Hashable],
) -> tuple[list[float], list[float], list[Hashable]]:
    """Keep only images where both methods have a defined lesion Dice (for paired tests)."""
    if not (len(dices_a) == len(dices_b) == len(group_ids)):
        raise ValueError(
            f"Length mismatch: {len(dices_a)} vs {len(dices_b)} dices, {len(group_ids)} groups"
        )
    kept = [
        (float(a), float(b), g)
        for a, b, g in zip(dices_a, dices_b, group_ids, strict=True)
        if a is not None and b is not None
    ]
    return [a for a, _, _ in kept], [b for _, b, _ in kept], [g for _, _, g in kept]


def lins_ccc(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    """Compute Lin's Concordance Correlation Coefficient."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Expected 1D arrays of equal length, got {x.shape} and {y.shape}")
    if x.size == 0:
        raise ValueError("Cannot compute Lin's CCC on empty arrays")
    if x.size == 1:
        return 1.0 if float(x[0]) == float(y[0]) else 0.0

    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    dx = x - mean_x
    dy = y - mean_y
    var_x = float(np.mean(dx * dx))
    var_y = float(np.mean(dy * dy))
    cov_xy = float(np.mean(dx * dy))
    denom = var_x + var_y + (mean_x - mean_y) ** 2
    if denom <= 0.0:
        return 1.0
    return float((2.0 * cov_xy) / denom)

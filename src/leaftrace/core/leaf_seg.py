"""Leaf foreground segmentation candidates (ExG-ExR, Lab chroma Otsu, 16-cell MAD border)."""
from __future__ import annotations

import cv2
import numpy as np

from leaftrace.core.types import LeafSegResult

LEAF_METHODS = ("exg_exr", "lab_chroma_otsu", "border_mad16")


def _fill_holes(mask_bool: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes safely even when foreground touches image edges."""
    if not np.any(mask_bool):
        return mask_bool
    padded = cv2.copyMakeBorder(
        mask_bool.astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    flood = padded.copy()
    h, w = flood.shape
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1] > 0
    return mask_bool | holes


def _largest_and_fill(binary_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep largest 8-connected foreground component, fill holes, and count >=5% leaves."""
    if not np.any(binary_mask):
        return np.zeros(binary_mask.shape, dtype=bool), 0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros(binary_mask.shape, dtype=bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    multi_count = int(np.sum(areas >= 0.05 * binary_mask.size))
    largest_id = int(np.argmax(areas)) + 1
    largest = _fill_holes(labels == largest_id)
    return largest, multi_count


def _segment_exg_exr(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    rgb_f = rgb.astype(np.float64) / 255.0
    denom = rgb_f[..., 0] + rgb_f[..., 1] + rgb_f[..., 2] + 1e-6
    r = rgb_f[..., 0] / denom
    g = rgb_f[..., 1] / denom
    b = rgb_f[..., 2] / denom
    score = 3.0 * g - 2.4 * r - b
    return _largest_and_fill(score > 0.0)


def _segment_lab_chroma_otsu(lab: np.ndarray) -> tuple[np.ndarray, int]:
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    if float(np.percentile(chroma, 99)) < 6.0:
        return np.zeros(chroma.shape, dtype=bool), 0
    scaled = np.clip(chroma * 2.0, 0.0, 255.0).astype(np.uint8)
    thr, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _largest_and_fill(chroma >= max(float(thr) / 2.0, 5.0))


def _border_cells_lab(lab: np.ndarray) -> np.ndarray:
    """Sample median Lab over 16 border cells (4 quadrants along each of the 4 edges)."""
    h, w = lab.shape[:2]
    band = max(2, round(0.05 * min(h, w)))
    strips = [
        lab[:band, :, :],
        lab[h - band :, :, :],
        lab[:, :band, :],
        lab[:, w - band :, :],
    ]
    cells: list[np.ndarray] = []
    for strip in strips:
        long_axis = 1 if strip.shape[1] >= strip.shape[0] else 0
        for part in np.array_split(strip, 4, axis=long_axis):
            cells.append(np.median(part.reshape(-1, 3), axis=0))
    return np.stack(cells, axis=0)


def _segment_border_mad16(lab: np.ndarray) -> tuple[np.ndarray, int, bool]:
    cells = _border_cells_lab(lab)
    med16 = np.median(cells, axis=0)
    dists = np.linalg.norm(cells - med16, axis=1)
    mad = float(np.median(np.abs(dists - np.median(dists))))
    valid = dists <= max(3.0 * mad, 1.5)
    if int(np.sum(valid)) < 8:
        mask, multi = _segment_lab_chroma_otsu(lab)
        return mask, multi, True

    bg_lab = np.median(cells[valid], axis=0)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    # For grayscale/low-chroma inputs, keep full Lab luminance separation.
    if float(np.percentile(chroma, 99)) < 6.0:
        d_bg = np.linalg.norm(lab - bg_lab, axis=-1)
        if float(np.percentile(d_bg, 99)) < 8.0:
            return np.zeros(d_bg.shape, dtype=bool), 0, False
        scaled = np.clip(d_bg * 2.0, 0.0, 255.0).astype(np.uint8)
        thr, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask, multi = _largest_and_fill(d_bg >= max(float(thr) / 2.0, 8.0))
        return mask, multi, False

    da = lab[..., 1] - bg_lab[1]
    db = lab[..., 2] - bg_lab[2]
    dL_raw = lab[..., 0] - bg_lab[0]
    # Gate cast shadows on neutral/cool paper while preserving green leaves and warm brown edge necrosis.
    is_leaf_chroma = (da < -4.0) | ((lab[..., 2] > 5.0) & (db > 4.0))
    dL = np.where(is_leaf_chroma, dL_raw * 0.5, 0.0)
    d_bg = np.sqrt(dL * dL + da * da + db * db)
    if float(np.percentile(d_bg, 99)) < 7.0:
        return np.zeros(d_bg.shape, dtype=bool), 0, False

    scaled = np.clip(d_bg * 2.0, 0.0, 255.0).astype(np.uint8)
    thr, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cand = is_leaf_chroma & (
        (d_bg >= max(float(thr) / 2.0, 7.0)) | ((d_bg >= 9.0) & (np.hypot(da, db) >= 6.0))
    )
    mask, multi = _largest_and_fill(cand)
    return mask, multi, False


def segment_leaf(rgb: np.ndarray, lab: np.ndarray, method: str = "border_mad16") -> LeafSegResult:
    """Segment leaf foreground using one of the three documented candidate methods."""
    if method not in LEAF_METHODS:
        raise ValueError(f"Unknown leaf_method '{method}'. Expected one of {LEAF_METHODS}")
    if method == "exg_exr":
        mask, multi = _segment_exg_exr(rgb)
        return LeafSegResult(mask=mask, method_used=method, multi_leaf_count=multi, fallback_used=False)
    if method == "lab_chroma_otsu":
        mask, multi = _segment_lab_chroma_otsu(lab)
        return LeafSegResult(mask=mask, method_used=method, multi_leaf_count=multi, fallback_used=False)
    mask, multi, fallback = _segment_border_mad16(lab)
    return LeafSegResult(mask=mask, method_used=method, multi_leaf_count=multi, fallback_used=fallback)

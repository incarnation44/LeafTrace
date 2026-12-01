"""정수 면적 축소: Python과 Rust가 같은 식을 쓰면 반올림까지 같다."""
from __future__ import annotations

import numpy as np

from leaftrace.constants import WORK_LONG_SIDE_PX


def _integrate(arr: np.ndarray, out_len: int) -> np.ndarray:
    """Compute division-free integer area sums along axis 0."""
    in_len = arr.shape[0]
    cumsum = np.zeros((in_len + 1, *arr.shape[1:]), dtype=np.int64)
    np.cumsum(arr, axis=0, out=cumsum[1:])
    pos = np.arange(out_len + 1, dtype=np.int64) * in_len
    quot, rem = pos // out_len, pos % out_len
    padded = np.concatenate([arr, np.zeros_like(arr[:1])], axis=0)
    rem_view = rem.reshape((-1, *(1 for _ in range(arr.ndim - 1))))
    return np.diff(out_len * cumsum[quot] + rem_view * padded[quot], axis=0)


def resize_area_int(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Downscale an (H, W, 3) uint8 image with exact integer area integration."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("rgb must have shape (H, W, 3) and dtype uint8")
    src_h, src_w = arr.shape[:2]
    if not (0 < width <= src_w and 0 < height <= src_h):
        raise ValueError(
            f"Target size ({width}, {height}) must be positive and <= ({src_w}, {src_h})"
        )
    if width == src_w and height == src_h:
        return arr.copy()

    acc = _integrate(arr.astype(np.int64), height)
    acc = _integrate(acc.swapaxes(0, 1), width).swapaxes(0, 1)
    denom = src_w * src_h
    return ((acc + denom // 2) // denom).astype(np.uint8)


def work_size(width: int, height: int, limit: int = WORK_LONG_SIDE_PX) -> tuple[int, int]:
    """Compute integer-rounded working dimensions bounded by limit on the long side."""
    if width <= 0 or height <= 0 or limit <= 0:
        raise ValueError(f"Dimensions and limit must be positive: ({width}, {height}, {limit})")
    long_side = max(width, height)
    if long_side <= limit:
        return width, height
    new_w = max(1, (2 * width * limit + long_side) // (2 * long_side))
    new_h = max(1, (2 * height * limit + long_side) // (2 * long_side))
    return new_w, new_h

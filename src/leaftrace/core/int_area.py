"""정수 면적 축소: Python과 Rust가 같은 식을 쓰면 반올림까지 같다."""
from __future__ import annotations

import numpy as np

from leaftrace.constants import WORK_LONG_SIDE_PX

_STRIP_OUT_ROWS = 64


def _integrate_slice(
    arr: np.ndarray,
    in_len: int,
    out_len: int,
    out_start: int,
    out_end: int,
) -> np.ndarray:
    """Compute exact integer area sums along axis 0 for output indices [out_start, out_end)."""
    pos = np.arange(out_start, out_end + 1, dtype=np.int64) * in_len
    quot, rem = pos // out_len, pos % out_len
    q0 = int(quot[0])
    q_end = min(int(quot[-1]) + (1 if int(rem[-1]) > 0 else 0), in_len)
    strip = arr[q0:q_end]
    strip_len = strip.shape[0]
    cumsum = np.zeros((strip_len + 1, *arr.shape[1:]), dtype=np.int64)
    if strip_len > 0:
        np.cumsum(strip, axis=0, dtype=np.int64, out=cumsum[1:])
    local_q = quot - q0
    safe_q = np.minimum(local_q, max(strip_len - 1, 0))
    rem_view = rem.reshape((-1, *(1 for _ in range(arr.ndim - 1))))
    tail = strip[safe_q].astype(np.int64, copy=False) if strip_len > 0 else 0
    return np.diff(out_len * cumsum[local_q] + rem_view * tail, axis=0)


def _integrate(arr: np.ndarray, out_len: int) -> np.ndarray:
    """Compute division-free integer area sums along axis 0."""
    return _integrate_slice(arr, arr.shape[0], out_len, 0, out_len)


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

    denom = src_w * src_h
    half = denom // 2
    out = np.empty((height, width, 3), dtype=np.uint8)
    for y0 in range(0, height, _STRIP_OUT_ROWS):
        y1 = min(y0 + _STRIP_OUT_ROWS, height)
        acc_y = _integrate_slice(arr, src_h, height, y0, y1)
        acc_xy = _integrate(acc_y.swapaxes(0, 1), width).swapaxes(0, 1)
        out[y0:y1] = ((acc_xy + half) // denom).astype(np.uint8)
    return out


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

"""Aspect-preserving padding ("letterbox") shared by U-Net training, inference and web.

A non-square photo is never stretched onto the square U-Net input. It is centred
on a canvas with the input's aspect ratio, the extra area is filled, and only then
is the canvas resized. Predictions are mapped back by resizing to the canvas and
cropping the original box. The rule is written down for the web and Rust ports in
docs/DECISIONS/SPEC-unet-preprocess.md; keep the three in step.

Fill values:

* images: per-channel *lower* median of the outermost pixel ring
  (``sorted(values)[(n - 1) // 2]``), an integer estimate of the backdrop that
  needs no rounding rule, so JS/Rust can match it bit for bit;
* masks: 0 (background).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class LetterboxBox(NamedTuple):
    """Padded canvas size and where the original (height, width) sits inside it."""

    pad_h: int
    pad_w: int
    top: int
    left: int
    height: int
    width: int

    @property
    def is_identity(self) -> bool:
        return self.pad_h == self.height and self.pad_w == self.width


def letterbox_box(height: int, width: int, out_h: int, out_w: int) -> LetterboxBox:
    """Smallest canvas with the ``out_h:out_w`` aspect that holds ``height x width``.

    The source is centred; an odd leftover pixel goes to the bottom/right. For a
    square target this is a ``max(h, w)`` square.
    """
    h, w, oh, ow = int(height), int(width), int(out_h), int(out_w)
    if min(h, w, oh, ow) <= 0:
        raise ValueError(f"letterbox sizes must be positive, got {(h, w)} -> {(oh, ow)}")
    if w * oh > h * ow:  # source is wider than the target: pad top/bottom
        pad_w = w
        pad_h = -(-w * oh // ow)
    else:  # source is taller (or equal): pad left/right
        pad_h = h
        pad_w = -(-h * ow // oh)
    return LetterboxBox(pad_h, pad_w, (pad_h - h) // 2, (pad_w - w) // 2, h, w)


def border_fill(rgb: np.ndarray) -> tuple[int, ...]:
    """Per-channel lower median of the outermost pixel ring."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    h, w, c = arr.shape
    if h == 0 or w == 0 or c == 0:
        raise ValueError(f"border_fill requires non-empty image, got shape {arr.shape}")
    if h <= 2 or w <= 2:
        ring = arr.reshape(-1, c)
    else:
        ring = np.concatenate([arr[0], arr[-1], arr[1:-1, 0], arr[1:-1, -1]], axis=0)
    ordered = np.sort(ring, axis=0)
    return tuple(int(v) for v in ordered[(ordered.shape[0] - 1) // 2])


def pad_to_box(arr: np.ndarray, box: LetterboxBox, fill: int | Sequence[int]) -> np.ndarray:
    """Place ``arr`` on a filled canvas described by ``box`` (no copy if identity)."""
    src = np.asarray(arr)
    if src.shape[:2] != (box.height, box.width):
        raise ValueError(f"array shape {src.shape[:2]} does not match box {box}")
    if box.is_identity:
        return src
    canvas = np.empty((box.pad_h, box.pad_w, *src.shape[2:]), dtype=src.dtype)
    canvas[...] = np.asarray(fill, dtype=src.dtype)
    canvas[box.top : box.top + box.height, box.left : box.left + box.width] = src
    return canvas


def letterbox_rgb(rgb: np.ndarray, out_h: int, out_w: int) -> tuple[np.ndarray, LetterboxBox]:
    """Pad an RGB image to the target aspect with its border colour."""
    box = letterbox_box(rgb.shape[0], rgb.shape[1], out_h, out_w)
    if box.is_identity:
        return np.asarray(rgb), box
    return pad_to_box(rgb, box, border_fill(rgb)), box


def letterbox_mask(mask: np.ndarray, out_h: int, out_w: int) -> tuple[np.ndarray, LetterboxBox]:
    """Pad a label mask to the target aspect with background (0)."""
    box = letterbox_box(mask.shape[0], mask.shape[1], out_h, out_w)
    return pad_to_box(mask, box, 0), box


def crop_box(arr: np.ndarray, box: LetterboxBox) -> np.ndarray:
    """Cut the original region back out of an array at canvas resolution (H, W, ...)."""
    if arr.shape[0] != box.pad_h or arr.shape[1] != box.pad_w:
        raise ValueError(f"array shape {arr.shape[:2]} is not the canvas of {box}")
    return arr[box.top : box.top + box.height, box.left : box.left + box.width]

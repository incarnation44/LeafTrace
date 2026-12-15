"""LeafTrace Phase 4 3-class U-Net trainer for Kaggle T4 / Colab T4.

This file is standalone and copy-and-run ready: it imports only the standard
library, numpy and Pillow at module import time. ``torch``,
``segmentation_models_pytorch``, ``onnxruntime`` and ``huggingface_hub`` are
imported lazily inside the stage functions, so the pure helpers stay importable
(and unit testable) on a CPU-only machine without those packages.

Stages (``--mode``):

* ``smoke``  - random-init encoder -> ONNX export -> ORT parity/size/SHA check.
* ``gate_b`` - 32 full=1 samples overfit sanity test (loss and lesion Dice),
  seeded and run with deterministic kernels so repeated runs match.
* ``train``  - ND-02 partial-supervision training with devval checkpointing.
  Every epoch also scores the real-photo ``ds16`` devval subset and the
  healthy-leaf false-positive rate; ``best.pt`` follows ``--select-metric``
  (default ``real_dice``), ``best_val_dice.pt`` keeps the old val-Dice best
  and ``last.pt`` the latest epoch.
* ``export`` - checkpoint (``--export-ckpt``, default best.pt) -> ONNX,
  Gate D parity, optional INT8 + manifest with a ``selection`` block.
  ``--export-sizes 256,384,512`` adds fixed-size ``leaftrace_unet_384.onnx`` /
  ``leaftrace_unet_512.onnx`` (+ ``MODEL_MANIFEST_384.json`` ...) next to the
  unchanged 256 file; ``--export-dynamic-hw`` adds one
  ``leaftrace_unet_dynhw.onnx`` with symbolic H/W axes checked at every size.
* ``all``    - smoke -> gate_b -> train -> export.
* ``cost``   - web inference cost table for ``--cost-backbones`` (params,
  FLOPs, ONNX size, ORT parity and CPU latency at 256); no data needed.

Backbones: ``--backbone`` picks a preset from :data:`BACKBONE_PRESETS`
(default ``b1`` = the baseline U-Net + MobileNetV3-Small). ``--arch`` and
``--encoder`` override the preset. Checkpoints record ``arch``/``encoder`` and
``export``/``--resume`` rebuild the model from them.

Example::

    python train_unet_kaggle.py --data-root /kaggle/input/leaftrace --mode all

Data layout expected under ``--data-root``: when ``manifest.csv`` exists at the
root (the DS-18 ``leaftrace-train.zip`` layout) samples are read from its
``split,image,mask,full`` columns with paths relative to the root, and any
``source_type`` column is preserved so Gate D can prefer real ``ds16`` images.
Otherwise every ``mapping.csv`` folder is scanned as a fallback. Masks may be
uint8 ``{0, 1, 2}`` label maps or raw ``{0, 128, 255}`` manual masks; when
``full`` is absent it is inferred from the mask (lesion pixels present -> 1).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ENCODER_NAME = "tu-tf_mobilenetv3_small_100"
DEFAULT_ARCH = "unet"
# --arch value -> segmentation_models_pytorch class name.
ARCH_CLASSES = {
    "unet": "Unet",
    "unetplusplus": "UnetPlusPlus",
    "fpn": "FPN",
    "deeplabv3plus": "DeepLabV3Plus",
    "segformer": "Segformer",
}
# Named (arch, encoder) pairs for the backbone experiments. ``b1`` is the
# current model; every encoder here exported to ONNX opset 17 in ``--mode cost``.
BACKBONE_PRESETS = {
    "b1": ("unet", ENCODER_NAME),
    "unet_mnv3l": ("unet", "tu-mobilenetv3_large_100"),
    "unet_effb0": ("unet", "tu-efficientnet_b0"),
    "unetpp_mnv3s": ("unetplusplus", ENCODER_NAME),
    "unetpp_mnv3l": ("unetplusplus", "tu-mobilenetv3_large_100"),
    "unetpp_effb0": ("unetplusplus", "tu-efficientnet_b0"),
    "fpn_effb0": ("fpn", "tu-efficientnet_b0"),
    "segformer_b0": ("segformer", "mit_b0"),
    "segformer_b1": ("segformer", "mit_b1"),
}
DEFAULT_BACKBONE = "b1"
INPUT_SIZE = 256
NUM_CLASSES = 3
SEED = 20261127
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_WEIGHTS = (1.0, 1.0, 4.0)
OPSET_VERSION = 17
# MobileNetV3-Small downsamples by 32; U-Net skip connections need H, W % 32 == 0.
EXPORT_SIZE_MULTIPLE = 32
DYNAMIC_HW_TAG = "dynhw"
DYNAMIC_HW_AXES = {
    "input": {2: "height", 3: "width"},
    "logits": {2: "height", 3: "width"},
}
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 16
DEFAULT_PATIENCE = 10
DEFAULT_LR = 3e-4
GATE_B_SAMPLES = 32
# The earlier baseline used 120 steps (30 passes over 32 samples at batch 8) and missed the
# 0.85 Dice / 0.1 loss bar twice (0.755/0.148, 0.748/0.152). 200 steps gives
# 50 passes; the thresholds themselves are unchanged.
GATE_B_STEPS_V1 = 120
GATE_B_STEPS = 200
GATE_B_LR = 1e-3
GATE_B_MAX_LOSS = 0.1
GATE_B_MIN_LESION_DICE = 0.85
GATE_D_MAX_ABS_DIFF = 1e-4
GATE_D_IMAGES = 20
ALLOWED_MASK_VALUES = {0, 128, 255}
ALLOWED_MASK_012_VALUES = {0, 1, 2}
HEALTHY_FP_RATIO_CUTOFF_PCT = 1.0
REAL_SOURCE_TAG = "ds16"
SELECT_METRICS = ("real_dice", "val_dice")
DEFAULT_SELECT_METRIC = "real_dice"
SELECT_MCID = 0.02
SELECT_MAX_HEALTHY_FP = 0.05
CHECKPOINT_FILES = {
    "best": "best.pt",
    "best_val_dice": "best_val_dice.pt",
    "last": "last.pt",
}
HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_lesion_dice",
    "val_leaf_dice",
    "lr",
    "elapsed_s",
    "real_lesion_dice",
    "real_ratio_mae_pp",
    "real_n",
    "devval_healthy_fp_rate",
    "devval_healthy_n",
    "best_val_dice_saved",
    "best_saved",
)

# Standalone Kaggle copy; tests/test_shared_helpers.py keeps it equal to leaftrace.paths.
FORBIDDEN_PATH_TOKENS = (
    "leaftrace_sealed",
    "test_manifest_pending_seal",
    "04_ds17_relabel",
)


def assert_safe_path(path: str | Path) -> None:
    """Reject sealed-test or pending-test-manifest paths before any read."""
    norm = str(path).replace("\\", "/").lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in norm:
            raise PermissionError(f"Access to sealed path is forbidden: {path}")


# Standalone Kaggle copy (no leaftrace import); parity checked in tests/test_shared_helpers.py.
def sha256_file(path: str | Path) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_mapping_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Read a mapping CSV as UTF-8 rows (never touches sealed paths)."""
    path = Path(csv_path)
    assert_safe_path(path)
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


# The loaders below mirror leaftrace.core.io.load_oriented_array on purpose: this
# script runs alone on Kaggle without the leaftrace package installed.
# tests/test_phase4_unet.py checks that both give identical arrays.


def load_mask_012(mask_path: str | Path) -> np.ndarray:
    """Load a mask as a uint8 {0, 1, 2} label array (EXIF orientation applied).

    Accepts both uint8 ``{0, 1, 2}`` label maps (DS-18 package) and raw manual
    masks using ``{0, 128, 255}`` (128 -> healthy leaf, 255 -> lesion). Any
    mixed or antialiased value (e.g. 77) raises instead of being guessed.
    """
    with Image.open(Path(mask_path)) as img:
        if img.mode != "L":
            raise ValueError(f"Expected grayscale ('L') mask, got '{img.mode}': {mask_path}")
        oriented = ImageOps.exif_transpose(img)
        oriented.load()
        raw = np.array(oriented, dtype=np.uint8)
    values = {int(v) for v in np.unique(raw)}
    if values <= ALLOWED_MASK_012_VALUES:
        return np.ascontiguousarray(raw, dtype=np.uint8)
    if values <= ALLOWED_MASK_VALUES:
        out = np.zeros(raw.shape, dtype=np.uint8)
        out[raw == 128] = 1
        out[raw == 255] = 2
        return out
    invalid = sorted(values - ALLOWED_MASK_VALUES - ALLOWED_MASK_012_VALUES)
    raise ValueError(f"Mask {mask_path} has invalid values {invalid}")


def load_rgb(image_path: str | Path) -> np.ndarray:
    """Load an image as a contiguous (H, W, 3) uint8 sRGB array (EXIF orientation applied)."""
    with Image.open(Path(image_path)) as img:
        oriented = ImageOps.exif_transpose(img)
        oriented.load()
        rgb = np.array(oriented.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


ASPECT_RTOL = 0.01


def check_same_aspect(
    image_hw: tuple[int, ...], mask_hw: tuple[int, ...], *, what: str
) -> None:
    """Raise instead of stretching a mask onto an image with another aspect ratio."""
    ih, iw = int(image_hw[0]), int(image_hw[1])
    mh, mw = int(mask_hw[0]), int(mask_hw[1])
    if min(ih, iw, mh, mw) <= 0:
        raise ValueError(f"ERR_EMPTY_IMAGE: {what} image {iw}x{ih}, mask {mw}x{mh}")
    image_ratio = iw / ih
    if abs(image_ratio - mw / mh) > ASPECT_RTOL * image_ratio:
        raise ValueError(f"ERR_ASPECT_MISMATCH: {what} image {iw}x{ih} vs mask {mw}x{mh}")


def load_pair(image_path: str | Path, mask_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an image and its {0, 1, 2} mask, refusing pairs with different aspect ratios."""
    rgb = load_rgb(image_path)
    label = load_mask_012(mask_path)
    check_same_aspect(rgb.shape, label.shape, what=Path(image_path).name)
    return rgb, label


def infer_full_from_mask(mask012: np.ndarray) -> int:
    """Infer the ND-02 ``full`` flag: 1 when the mask actually contains lesion."""
    return int(bool(np.any(np.asarray(mask012) == 2)))


@dataclass(frozen=True)
class Sample:
    """One image/mask training pair with its split and ND-02 supervision flag."""

    key: str
    image: Path
    mask: Path
    split: str
    full: int
    source_type: str = ""


def _normalize_split(raw: str, folder_name: str) -> str:
    split = (raw or "").strip().lower()
    if not split:
        lowered = folder_name.lower()
        return "devval" if ("val" in lowered or "dev" in lowered) else "train"
    if split in ("val", "valid", "dev", "devval", "development"):
        return "devval"
    return split


def _row_full(row: dict[str, str], mask_path: Path) -> int:
    value = (row.get("full") or "").strip()
    if value in ("0", "1"):
        return int(value)
    return infer_full_from_mask(load_mask_012(mask_path))


def _is_excluded(path: str | Path, tokens: tuple[str, ...]) -> bool:
    """Return True when a path contains any caller-supplied exclude token."""
    norm = str(path).replace("\\", "/").lower()
    return any(token.lower() in norm for token in tokens if token)


def has_lesion_pixels(mask_path: str | Path) -> bool:
    """Return True when a mask file contains lesion pixels (class 2)."""
    return bool(np.any(load_mask_012(mask_path) == 2))


def sample_tag(sample: Sample) -> str:
    """Return the evaluation tag of a sample (``"ds16"`` for real photos).

    ``source_type`` from ``manifest.csv`` wins. Without it (``mapping.csv``
    fallback) a ``ds16`` folder name in the key marks a real photo.
    """
    source = (sample.source_type or "").strip().lower()
    if source:
        return source
    return REAL_SOURCE_TAG if REAL_SOURCE_TAG in sample.key.lower() else ""


def _load_manifest_samples(root: Path, manifest: Path) -> list[Sample]:
    """Load samples from a DS-18 ``manifest.csv`` (paths relative to ``root``)."""
    samples: list[Sample] = []
    for row in read_mapping_rows(manifest):
        image_rel = (row.get("image") or "").strip()
        mask_rel = (row.get("mask") or "").strip()
        if not image_rel or not mask_rel:
            continue
        image_path = root / image_rel
        mask_path = root / mask_rel
        assert_safe_path(image_path)
        assert_safe_path(mask_path)
        if not (image_path.is_file() and mask_path.is_file()):
            continue
        source_type = (row.get("source_type") or "").strip()
        samples.append(
            Sample(
                key=f"{source_type or 'manifest'}/{image_rel}",
                image=image_path,
                mask=mask_path,
                split=_normalize_split(row.get("split", ""), root.name),
                full=_row_full(row, mask_path),
                source_type=source_type,
            )
        )
    samples.sort(key=lambda s: s.key)
    return samples


def discover_samples(
    data_root: str | Path, *, exclude: tuple[str, ...] = ()
) -> list[Sample]:
    """Discover image/mask pairs from ``manifest.csv`` or ``mapping.csv`` folders.

    A root-level ``manifest.csv`` (DS-18 package layout) takes precedence; the
    ``mapping.csv`` folder scan is the fallback. ``exclude`` holds
    case-insensitive substring tokens that must never be scanned.
    """
    root = Path(data_root)
    assert_safe_path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")

    manifest = root / "manifest.csv"
    if manifest.is_file():
        assert_safe_path(manifest)
        if not _is_excluded(manifest, exclude):
            return _load_manifest_samples(root, manifest)

    samples: list[Sample] = []
    for mapping in sorted(root.rglob("mapping.csv")):
        assert_safe_path(mapping)
        if _is_excluded(mapping, exclude):
            continue
        folder = mapping.parent
        for row in read_mapping_rows(mapping):
            image_name = (row.get("work_image") or "").strip()
            mask_name = (row.get("expected_mask") or "").strip()
            if not image_name or not mask_name:
                continue
            image_path = folder / "images" / image_name
            mask_path = folder / "masks" / mask_name
            if not (image_path.is_file() and mask_path.is_file()):
                continue
            samples.append(
                Sample(
                    key=f"{folder.name}/{image_name}",
                    image=image_path,
                    mask=mask_path,
                    split=_normalize_split(row.get("split", ""), folder.name),
                    full=_row_full(row, mask_path),
                )
            )
    samples.sort(key=lambda s: s.key)
    return samples


def split_train_dev(
    samples: list[Sample],
    *,
    dev_fraction: float = 0.1,
    seed: int = SEED,
) -> tuple[list[Sample], list[Sample]]:
    """Return (train, devval); hold out a deterministic dev slice when no val split exists."""
    train_pool = [s for s in samples if s.split == "train"]
    dev_pool = [s for s in samples if s.split == "devval"]
    if dev_pool or dev_fraction <= 0.0 or not train_pool:
        return train_pool, dev_pool

    rng = random.Random(seed)
    indexed = list(enumerate(train_pool))
    rng.shuffle(indexed)
    n_dev = max(1, round(dev_fraction * len(train_pool)))
    dev_idx = {idx for idx, _ in indexed[:n_dev]}
    train = [s for i, s in enumerate(train_pool) if i not in dev_idx]
    dev = [s for i, s in enumerate(train_pool) if i in dev_idx]
    return train, dev


# Letterbox copy of leaftrace.core.letterbox (Kaggle runs this file without the
# package). Non-square inputs are padded to a square, never stretched, exactly like
# build_ds18_package and inference; tests/test_letterbox.py checks the copies match.


def letterbox_box(height: int, width: int, out_h: int, out_w: int) -> tuple[int, int, int, int]:
    """Return (pad_h, pad_w, top, left) of the centred ``out_h:out_w`` canvas."""
    h, w, oh, ow = int(height), int(width), int(out_h), int(out_w)
    if min(h, w, oh, ow) <= 0:
        raise ValueError(f"letterbox sizes must be positive, got {(h, w)} -> {(oh, ow)}")
    if w * oh > h * ow:
        pad_w, pad_h = w, -(-w * oh // ow)
    else:
        pad_h, pad_w = h, -(-h * ow // oh)
    return pad_h, pad_w, (pad_h - h) // 2, (pad_w - w) // 2


def border_fill(rgb: np.ndarray) -> tuple[int, ...]:
    """Per-channel lower median of the outermost pixel ring."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = arr[..., None]
    h, w = arr.shape[:2]
    if h <= 2 or w <= 2:
        ring = arr.reshape(-1, arr.shape[2])
    else:
        ring = np.concatenate([arr[0], arr[-1], arr[1:-1, 0], arr[1:-1, -1]], axis=0)
    ordered = np.sort(ring, axis=0)
    return tuple(int(v) for v in ordered[(ordered.shape[0] - 1) // 2])


def letterbox_square(arr: np.ndarray, fill: int | tuple[int, ...] | None = None) -> np.ndarray:
    """Pad to a centred square; ``fill=None`` uses the border colour (images)."""
    src = np.asarray(arr)
    h, w = src.shape[:2]
    pad_h, pad_w, top, left = letterbox_box(h, w, 1, 1)
    if (pad_h, pad_w) == (h, w):
        return src
    value = border_fill(src) if fill is None else fill
    canvas = np.empty((pad_h, pad_w, *src.shape[2:]), dtype=src.dtype)
    canvas[...] = np.asarray(value, dtype=src.dtype)
    canvas[top : top + h, left : left + w] = src
    return canvas


# Integer area downscale copy of leaftrace.core.int_area.resize_area_int, so a source
# larger than ``size`` is reduced with the same pixels as inference and DS-18
# (tests/test_phase4_unet.py checks the copy matches).


def _integrate_area(arr: np.ndarray, out_len: int) -> np.ndarray:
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
    acc = _integrate_area(arr.astype(np.int64), height)
    acc = _integrate_area(acc.swapaxes(0, 1), width).swapaxes(0, 1)
    denom = src_w * src_h
    return ((acc + denom // 2) // denom).astype(np.uint8)


def normalize_rgb(rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Letterbox to a square, resize to ``size`` and normalize to float32 CHW input.

    Larger sources use the integer area kernel and smaller ones bilinear upscaling,
    the same rule as ``leaftrace.unet.preprocess_unet_rgb`` (SPEC-unet-preprocess.md).
    """
    import cv2

    src = np.ascontiguousarray(letterbox_square(np.asarray(rgb, dtype=np.uint8)))
    if src.shape[0] != size or src.shape[1] != size:
        if src.shape[0] >= size and src.shape[1] >= size:
            src = resize_area_int(src, size, size)
        else:
            src = cv2.resize(src, (size, size), interpolation=cv2.INTER_LINEAR)
    x = src.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1)), dtype=np.float32)


def resize_mask(mask012: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Letterbox with background (0), then nearest-neighbour resize to ``size`` square."""
    import cv2

    arr = letterbox_square(np.asarray(mask012, dtype=np.uint8), fill=0)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(arr, dtype=np.uint8)


AUG_PRESETS = ("default", "color_strong")
DEFAULT_AUG_PRESET = "default"
EDGE_WEIGHT_BOOST = 2.0
SMALL_LESION_BOOST = 2.0
EDGE_KERNEL_SIZE = 5
SMALL_LESION_KERNEL = 9


def _apply_color_strong_aug(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stronger lighting, contrast, HSV shift and shadow-ramp augmentation.

    Targets B1's real-photo failure modes: dark water-soaked Late blight missed
    under dim lighting and gray-brown margin necrosis confused with background.
    """
    import cv2

    img = np.asarray(rgb, dtype=np.float32)
    # Brightness + contrast around per-channel mean
    gain = float(rng.uniform(0.65, 1.35))
    contrast = float(rng.uniform(0.75, 1.30))
    ch_mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - ch_mean) * contrast + ch_mean * gain
    img = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

    # HSV hue/saturation shift (OpenCV hue range is [0, 179])
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_shift = float(rng.uniform(-8.0, 8.0))
    sat_scale = float(rng.uniform(0.70, 1.35))
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0.0, 255.0)
    img = cv2.cvtColor(np.clip(np.rint(hsv), 0.0, 255.0).astype(np.uint8), cv2.COLOR_HSV2RGB)

    # Random directional illumination / shadow ramp (50% probability)
    if float(rng.random()) < 0.5:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        proj = (xx / max(1, w - 1) - 0.5) * math.cos(angle) + (
            yy / max(1, h - 1) - 0.5
        ) * math.sin(angle)
        lo = float(rng.uniform(0.70, 0.92))
        hi = float(rng.uniform(1.02, 1.15))
        ramp = lo + (hi - lo) * np.clip(proj + 0.5, 0.0, 1.0)
        img = np.clip(np.rint(img.astype(np.float32) * ramp[..., None]), 0.0, 255.0).astype(
            np.uint8
        )
    return np.ascontiguousarray(img)


def d4_augment(
    rgb: np.ndarray,
    mask012: np.ndarray,
    rng: np.random.Generator,
    *,
    brightness_range: tuple[float, float] = (0.8, 1.2),
    preset: str = DEFAULT_AUG_PRESET,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply D4 rot90, a horizontal flip and colour/lighting jitter to an image/mask pair."""
    if preset not in AUG_PRESETS:
        raise ValueError(f"unknown aug preset {preset!r}; choose from {AUG_PRESETS}")
    k = int(rng.integers(0, 4))
    image = np.ascontiguousarray(np.rot90(rgb, k=k))
    label = np.ascontiguousarray(np.rot90(mask012, k=k))
    if bool(rng.integers(0, 2)):
        image = np.ascontiguousarray(image[:, ::-1])
        label = np.ascontiguousarray(label[:, ::-1])
    if preset == "color_strong":
        image = _apply_color_strong_aug(image, rng)
    else:
        gain = float(rng.uniform(*brightness_range))
        image = np.clip(np.rint(image.astype(np.float32) * gain), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image), label


class LeafMaskDataset:
    """Map-style dataset (plain class so it imports without torch)."""

    def __init__(
        self,
        samples: list[Sample],
        *,
        augment: bool = False,
        seed: int = SEED,
        size: int = INPUT_SIZE,
        aug_preset: str = DEFAULT_AUG_PRESET,
    ) -> None:
        if aug_preset not in AUG_PRESETS:
            raise ValueError(f"unknown aug preset {aug_preset!r}; choose from {AUG_PRESETS}")
        self.samples = list(samples)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.size = int(size)
        self.aug_preset = aug_preset
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used for deterministic per-epoch augmentation seeding."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[object, object, object]:
        import torch

        sample = self.samples[index]
        rgb, label = load_pair(sample.image, sample.mask)
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            rgb, label = d4_augment(rgb, label, rng, preset=self.aug_preset)
        x = torch.from_numpy(normalize_rgb(rgb, self.size))
        y = torch.from_numpy(resize_mask(label, self.size).astype(np.int64))
        full = torch.tensor(float(sample.full), dtype=torch.float32)
        return x, y, full


def _torch() -> object:
    """Import torch lazily."""
    import torch

    return torch


def _smp() -> object:
    """Import segmentation_models_pytorch lazily."""
    import segmentation_models_pytorch as smp

    return smp


def resolve_backbone(
    backbone: str | None = None,
    arch: str | None = None,
    encoder: str | None = None,
) -> tuple[str, str]:
    """Return ``(arch, encoder)`` from a preset name plus optional overrides."""
    name = backbone or DEFAULT_BACKBONE
    if name not in BACKBONE_PRESETS:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONE_PRESETS)}")
    preset_arch, preset_encoder = BACKBONE_PRESETS[name]
    final_arch = (arch or preset_arch).strip().lower()
    if final_arch not in ARCH_CLASSES:
        raise ValueError(f"unknown arch {final_arch!r}; choose from {sorted(ARCH_CLASSES)}")
    final_encoder = (encoder or preset_encoder).strip()
    if not final_encoder:
        raise ValueError("encoder name is empty")
    return final_arch, final_encoder


def args_backbone(args: argparse.Namespace) -> tuple[str, str]:
    """``(arch, encoder)`` for parsed CLI args (old Namespaces default to B1)."""
    return resolve_backbone(
        getattr(args, "backbone", None),
        getattr(args, "arch", None),
        getattr(args, "encoder", None),
    )


def encoder_weights_value(encoder: str, pretrained: bool) -> object:
    """smp ``encoder_weights``: ``True`` for timm ``tu-`` encoders (baseline setting),
    ``"imagenet"`` for smp's own encoders such as ``mit_b0``."""
    if not pretrained:
        return None
    return True if encoder.startswith("tu-") else "imagenet"


def build_model(
    *,
    pretrained: bool,
    arch: str = DEFAULT_ARCH,
    encoder: str = ENCODER_NAME,
) -> object:
    """Create the 3-class segmentation model (default: baseline U-Net + MobileNetV3-Small)."""
    smp = _smp()
    if arch not in ARCH_CLASSES:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCH_CLASSES)}")
    cls = getattr(smp, ARCH_CLASSES[arch])
    return cls(
        encoder,
        encoder_weights=encoder_weights_value(encoder, pretrained),
        in_channels=3,
        classes=NUM_CLASSES,
    )


def checkpoint_backbone(checkpoint: dict[str, object]) -> tuple[str, str]:
    """``(arch, encoder)`` stored in a checkpoint; pre-backbone checkpoints are B1."""
    arch = str(checkpoint.get("arch") or DEFAULT_ARCH)
    encoder = str(checkpoint.get("encoder") or ENCODER_NAME)
    return arch, encoder


def loss_class_weights(loss: str) -> tuple[float, ...]:
    """CE class weights actually used by ``loss`` (recorded in the model manifest)."""
    return AREA_CE2_WEIGHTS if str(loss) == "nd02_area_ce2" else CLASS_WEIGHTS


def checkpoint_seed(checkpoint: dict[str, object], fallback: int) -> int:
    """Training seed stored in a checkpoint; ``fallback`` (``--seed``) for old ones."""
    value = checkpoint.get("seed")
    return int(value) if value is not None else int(fallback)  # type: ignore[arg-type]


def check_resume_compatible(
    checkpoint: dict[str, object],
    *,
    arch: str,
    encoder: str,
    train_size: int,
    loss: str,
    real_repeat: int,
    aug_preset: str = DEFAULT_AUG_PRESET,
    seed: int | None = None,
    select_metric: str | None = None,
) -> None:
    """Refuse ``--resume`` when ``last.pt`` was trained with other settings.

    Checkpoints written before a key existed are treated as the v1/B1 default
    (U-Net + MobileNetV3-Small, 256, ``nd02``, real repeat 1, ``default`` aug).
    ``seed`` and ``select_metric`` are compared only when both the caller and the
    checkpoint have them, since old checkpoints did not store them.
    """
    stored = {
        "backbone": checkpoint_backbone(checkpoint),
        "train_size": int(checkpoint.get("input_size") or INPUT_SIZE),  # type: ignore[arg-type]
        "loss": str(checkpoint.get("loss") or "nd02"),
        "real_repeat": max(1, int(checkpoint.get("real_repeat") or 1)),  # type: ignore[arg-type]
        "aug_preset": str(checkpoint.get("aug_preset") or DEFAULT_AUG_PRESET),
    }
    wanted = {
        "backbone": (arch, encoder),
        "train_size": int(train_size),
        "loss": str(loss),
        "real_repeat": max(1, int(real_repeat)),
        "aug_preset": str(aug_preset),
    }
    if seed is not None and checkpoint.get("seed") is not None:
        stored["seed"] = int(checkpoint["seed"])  # type: ignore[arg-type]
        wanted["seed"] = int(seed)
    if select_metric is not None and checkpoint.get("select_metric") is not None:
        stored["select_metric"] = str(checkpoint["select_metric"])
        wanted["select_metric"] = str(select_metric)
    diff = [f"{k}: last.pt {stored[k]!r} != args {wanted[k]!r}" for k in stored if stored[k] != wanted[k]]
    if diff:
        raise RuntimeError("--resume settings differ from last.pt: " + "; ".join(diff))


def restore_schedule_state(
    checkpoint: dict[str, object], scheduler: object, scaler: object, *, epochs_run: int
) -> str:
    """Restore the LR scheduler and AMP GradScaler of a resumed run.

    Checkpoints that stored them are loaded as is. Older ones only stored the
    epoch count, so the learning rate is reset to ``initial_lr`` and the cosine
    scheduler is stepped forward ``epochs_run`` times, which retraces the LRs of
    the original run; the GradScaler keeps its fresh state.
    Returns ``"stored"`` or ``"replayed"``.
    """
    if checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])  # type: ignore[attr-defined]
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])  # type: ignore[attr-defined]
        return "stored"
    import warnings

    for group in scheduler.optimizer.param_groups:  # type: ignore[attr-defined]
        group["lr"] = group.get("initial_lr", group["lr"])
    with warnings.catch_warnings():
        # scheduler.step() before optimizer.step() warns; here it only replays epochs.
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(max(0, int(epochs_run))):
            scheduler.step()  # type: ignore[attr-defined]
    return "replayed"


def nd02_loss(logits: object, target: object, full: object) -> object:
    """Exact ND-02 loss, sample-weighted per the ND-02 partial-supervision rule.

    For ``full == 1`` samples: ``0.5 * WCE(weights=[1.0, 1.0, 4.0]) + 0.5 * 3-class Dice``.
    For ``full == 0`` samples: ``mean(where(y == 0, -logp[:, 0], -logsumexp(logp[:, 1:])))``.
    The two branch losses are computed per sample and blended with the ``full``
    flag, so a partially labelled sample never contributes lesion supervision.
    """
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=1)
    weight = torch.tensor(CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
    wce_px = F.nll_loss(logp, target, weight=weight, reduction="none")
    wce_per_sample = wce_px.flatten(1).mean(1)

    probs = torch.exp(logp)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).to(probs.dtype)
    dims = (2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice_per_class = (2.0 * inter + 1e-6) / (denom + 1e-6)
    dice_per_sample = 1.0 - dice_per_class.mean(1)
    full_per_sample = 0.5 * wce_per_sample + 0.5 * dice_per_sample

    fg_logp = torch.logsumexp(logp[:, 1:], dim=1)
    bg_term = -logp[:, 0]
    partial_px = torch.where(target == 0, bg_term, -fg_logp)
    partial_per_sample = partial_px.flatten(1).mean(1)

    w = full.to(full_per_sample.dtype)
    return (w * full_per_sample + (1.0 - w) * partial_per_sample).mean()


LOSS_CHOICES = ("nd02", "focal_tversky", "edge_small", "nd02_area", "nd02_area_ce2")
AREA_LAMBDA = 0.5  # weight of the per-image lesion-ratio SmoothL1 term (nd02_area*)
AREA_BETA = 0.05  # SmoothL1 transition point, in ratio units (5 percentage points)
AREA_CE2_WEIGHTS = (1.0, 1.0, 2.0)


def nd02_area_loss(
    logits: object, target: object, full: object, class_weights: tuple[float, ...] = CLASS_WEIGHTS
) -> object:
    """ND-02 plus a per-image lesion-area-ratio SmoothL1 term on ``full == 1`` samples.

    The soft ratio is ``sum(p_lesion) / sum(p_leaf + p_lesion)`` and the target is
    ``lesion px / leaf px``; images without any labelled leaf are left out of the
    area term. ``full == 0`` samples keep the exact ND-02 partial term.
    """
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=1)
    weight = torch.tensor(class_weights, dtype=logits.dtype, device=logits.device)
    wce_per_sample = F.nll_loss(logp, target, weight=weight, reduction="none").flatten(1).mean(1)

    probs = torch.exp(logp)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).to(probs.dtype)
    dims = (2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice_per_class = (2.0 * inter + 1e-6) / (denom + 1e-6)
    dice_per_sample = 1.0 - dice_per_class.mean(1)

    soft_les = probs[:, 2].flatten(1).sum(1)
    soft_leaf = (probs[:, 1] + probs[:, 2]).flatten(1).sum(1)
    gt_les = onehot[:, 2].flatten(1).sum(1)
    gt_leaf = (onehot[:, 1] + onehot[:, 2]).flatten(1).sum(1)
    has_leaf = (gt_leaf > 0).to(probs.dtype)
    pred_ratio = soft_les / soft_leaf.clamp_min(1.0)
    gt_ratio = gt_les / gt_leaf.clamp_min(1.0)
    area = F.smooth_l1_loss(pred_ratio, gt_ratio, beta=AREA_BETA, reduction="none") * has_leaf

    full_per_sample = 0.5 * wce_per_sample + 0.5 * dice_per_sample + AREA_LAMBDA * area

    fg_logp = torch.logsumexp(logp[:, 1:], dim=1)
    partial_px = torch.where(target == 0, -logp[:, 0], -fg_logp)
    partial_per_sample = partial_px.flatten(1).mean(1)

    w = full.to(full_per_sample.dtype)
    return (w * full_per_sample + (1.0 - w) * partial_per_sample).mean()


def nd02_area_ce2_loss(logits: object, target: object, full: object) -> object:
    """``nd02_area`` with the lesion CE weight lowered from 4 to 2."""
    return nd02_area_loss(logits, target, full, class_weights=AREA_CE2_WEIGHTS)
TVERSKY_ALPHA = 0.3  # false-positive weight
TVERSKY_BETA = 0.7  # false-negative (missed lesion) weight
TVERSKY_GAMMA = 0.75


def edge_small_pixel_weights_np(mask012: np.ndarray) -> np.ndarray:
    """Per-pixel spatial weights (mean 1.0) up-weighting leaf edges and tiny lesions.

    Pure NumPy/OpenCV reference implementation (no torch needed for tests) matching
    :func:`edge_small_loss`:
    - 5x5 morphological boundary band of ``mask012 >= 1`` gets ``+EDGE_WEIGHT_BOOST``
      so gray-brown margin necrosis is not dropped to background.
    - Lesion pixels (``mask012 == 2``) get ``+SMALL_LESION_BOOST * (1 - local_density)``
      over a 9x9 box so tiny spots (<16 px) receive stronger CE gradients.
    """
    import cv2

    arr = np.asarray(mask012, dtype=np.uint8)
    leaf = (arr >= 1).astype(np.uint8)
    lesion = (arr == 2).astype(np.float32)

    k_edge = np.ones((EDGE_KERNEL_SIZE, EDGE_KERNEL_SIZE), dtype=np.uint8)
    dil = cv2.dilate(leaf, k_edge)
    ero = cv2.erode(leaf, k_edge)
    edge_band = (dil > ero).astype(np.float32)

    local_density = cv2.blur(
        lesion,
        (SMALL_LESION_KERNEL, SMALL_LESION_KERNEL),
        borderType=cv2.BORDER_CONSTANT,
    )
    small_boost = lesion * (1.0 - np.clip(local_density, 0.0, 1.0))

    raw = 1.0 + EDGE_WEIGHT_BOOST * edge_band + SMALL_LESION_BOOST * small_boost
    mean_val = float(raw.mean())
    return (raw / mean_val).astype(np.float32) if mean_val > 0.0 else np.ones_like(raw, np.float32)


def edge_small_loss(logits: object, target: object, full: object) -> object:
    """ND-02 variant with spatial WCE weights on leaf margins and small lesion spots.

    Keeps the balanced 3-class Dice term (unlike Focal Tversky) so area calibration
    and healthy FP stay stable while focusing CE gradients on margin necrosis and
    tiny spots (<16 px). ``full == 0`` samples keep the exact ND-02 partial term.
    """
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=1)
    weight = torch.tensor(CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
    wce_px = F.nll_loss(logp, target, weight=weight, reduction="none")

    leaf_f = (target >= 1).to(torch.float32).unsqueeze(1)
    pad_e = EDGE_KERNEL_SIZE // 2
    dil = F.max_pool2d(leaf_f, kernel_size=EDGE_KERNEL_SIZE, stride=1, padding=pad_e)
    ero = -F.max_pool2d(-leaf_f, kernel_size=EDGE_KERNEL_SIZE, stride=1, padding=pad_e)
    edge_band = ((dil - ero) > 0.5).to(torch.float32).squeeze(1)

    lesion_f = (target == 2).to(torch.float32).unsqueeze(1)
    pad_s = SMALL_LESION_KERNEL // 2
    local_density = F.avg_pool2d(
        lesion_f,
        kernel_size=SMALL_LESION_KERNEL,
        stride=1,
        padding=pad_s,
        count_include_pad=True,
    ).squeeze(1)
    small_boost = (target == 2).to(torch.float32) * (1.0 - local_density.clamp(0.0, 1.0))

    px_w = 1.0 + EDGE_WEIGHT_BOOST * edge_band + SMALL_LESION_BOOST * small_boost
    px_w = px_w / px_w.flatten(1).mean(1, keepdim=True).unsqueeze(-1).clamp_min(1e-4)
    wce_per_sample = (wce_px * px_w.to(wce_px.dtype)).flatten(1).mean(1)

    probs = torch.exp(logp)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).to(probs.dtype)
    dims = (2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice_per_class = (2.0 * inter + 1e-6) / (denom + 1e-6)
    dice_per_sample = 1.0 - dice_per_class.mean(1)
    full_per_sample = 0.5 * wce_per_sample + 0.5 * dice_per_sample

    fg_logp = torch.logsumexp(logp[:, 1:], dim=1)
    partial_px = torch.where(target == 0, -logp[:, 0], -fg_logp)
    partial_per_sample = partial_px.flatten(1).mean(1)

    w = full.to(full_per_sample.dtype)
    return (w * full_per_sample + (1.0 - w) * partial_per_sample).mean()


def focal_tversky_loss(logits: object, target: object, full: object) -> object:
    """ND-02 variant whose lesion Dice term becomes a Focal Tversky term.

    For ``full == 1`` samples: ``0.5 * WCE(weights=[1.0, 1.0, 4.0])`` plus ``0.5 *``
    the mean of ``[1 - Dice(bg), 1 - Dice(leaf), (1 - TI(lesion)) ** gamma]`` where
    ``TI = TP / (TP + alpha * FP + beta * FN)`` (alpha 0.3, beta 0.7, gamma 0.75),
    so a missed lesion pixel costs more than a false one. ``full == 0`` samples keep
    the exact ND-02 partial term.
    """
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits, dim=1)
    weight = torch.tensor(CLASS_WEIGHTS, dtype=logits.dtype, device=logits.device)
    wce_per_sample = F.nll_loss(logp, target, weight=weight, reduction="none").flatten(1).mean(1)

    probs = torch.exp(logp)
    onehot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).to(probs.dtype)
    dims = (2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice_loss = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
    fp = (probs * (1.0 - onehot)).sum(dims)
    fn = ((1.0 - probs) * onehot).sum(dims)
    tversky = (inter + 1e-6) / (inter + TVERSKY_ALPHA * fp + TVERSKY_BETA * fn + 1e-6)
    lesion_term = (1.0 - tversky[:, 2]).clamp_min(0.0) ** TVERSKY_GAMMA
    per_class = torch.stack((dice_loss[:, 0], dice_loss[:, 1], lesion_term), dim=1)
    full_per_sample = 0.5 * wce_per_sample + 0.5 * per_class.mean(1)

    fg_logp = torch.logsumexp(logp[:, 1:], dim=1)
    partial_px = torch.where(target == 0, -logp[:, 0], -fg_logp)
    partial_per_sample = partial_px.flatten(1).mean(1)

    w = full.to(full_per_sample.dtype)
    return (w * full_per_sample + (1.0 - w) * partial_per_sample).mean()


def train_loss_fn(name: str) -> object:
    """Return the training loss callable for ``--loss``."""
    if name == "nd02":
        return nd02_loss
    if name == "focal_tversky":
        return focal_tversky_loss
    if name == "edge_small":
        return edge_small_loss
    if name == "nd02_area":
        return nd02_area_loss
    if name == "nd02_area_ce2":
        return nd02_area_ce2_loss
    raise ValueError(f"unknown loss {name!r}; choose from {LOSS_CHOICES}")


def repeat_real_samples(samples: list[Sample], repeat: int) -> list[Sample]:
    """Append ``repeat - 1`` extra copies of the real-photo (ds16) full=1 samples.

    ``repeat <= 1`` returns the list unchanged (v1/B1 behaviour). Copies keep the
    same files, so each repeat still gets its own per-index augmentation draw.
    """
    if repeat <= 1:
        return list(samples)
    real = [s for s in samples if s.full == 1 and sample_tag(s) == REAL_SOURCE_TAG]
    return list(samples) + real * (int(repeat) - 1)


# Standalone Kaggle copy (no leaftrace import); parity checked in tests/test_shared_helpers.py.
def binary_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Binary Dice with both-empty -> 1.0 and one-empty -> 0.0."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(target, dtype=bool)
    p_sum = int(np.sum(p))
    t_sum = int(np.sum(t))
    if p_sum == 0 and t_sum == 0:
        return 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0
    return 2.0 * float(np.sum(p & t)) / float(p_sum + t_sum)


@dataclass
class EvalMetrics:
    """Aggregated validation metrics used for checkpoint selection and gates."""

    loss: float
    leaf_dice: float
    lesion_dice: float
    n: int
    n_lesion: int = 0
    healthy_fp_rate: float = 0.0
    n_healthy: int = 0
    real_n: int = 0
    real_lesion_dice: float | None = None
    real_ratio_mae_pp: float | None = None

    @property
    def devval_healthy_fp_rate(self) -> float:
        """Healthy-leaf false-positive rate over devval full=1 samples without GT lesion."""
        return self.healthy_fp_rate

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "loss": round(self.loss, 6),
            "leaf_dice": round(self.leaf_dice, 6),
            "lesion_dice": round(self.lesion_dice, 6),
            "n": self.n,
            "n_lesion": self.n_lesion,
            "healthy_fp_rate": round(self.healthy_fp_rate, 6),
            "n_healthy": self.n_healthy,
            "real_n": self.real_n,
            "real_lesion_dice": _round_opt(self.real_lesion_dice),
            "real_ratio_mae_pp": _round_opt(self.real_ratio_mae_pp),
        }


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    """Round a float, keeping ``None`` (and mapping NaN to ``None``)."""
    if value is None:
        return None
    fval = float(value)
    if math.isnan(fval):
        return None
    return round(fval, digits)


@dataclass
class PredictionScores:
    """Per-batch accounting for diseased Dice and healthy false positives."""

    leaf_scores: list[float]
    lesion_scores: list[float]
    n_lesion: int
    n_healthy: int
    healthy_fp: int


def score_predictions(pred: np.ndarray, gt: np.ndarray, full: np.ndarray) -> PredictionScores:
    """Score a batch of argmax predictions without torch.

    ``lesion_scores`` only receives samples whose ground truth actually contains
    lesion pixels, so empty-mask 1.0 Dice cannot inflate lesion Dice. Healthy
    ``full=1`` samples instead count as false positives when the predicted lesion
    ratio exceeds 1.0% or no leaf is predicted at all.
    """
    leaf_scores: list[float] = []
    lesion_scores: list[float] = []
    n_lesion = 0
    n_healthy = 0
    healthy_fp = 0
    for pred_i, gt_i, full_i in zip(pred, gt, full, strict=True):
        leaf_px = int(np.sum(pred_i >= 1))
        leaf_scores.append(binary_dice(pred_i >= 1, gt_i >= 1))
        if bool(np.any(gt_i == 2)):
            lesion_scores.append(binary_dice(pred_i == 2, gt_i == 2))
            n_lesion += 1
        elif float(full_i) > 0.5:
            n_healthy += 1
            lesion_px = int(np.sum(pred_i == 2))
            if leaf_px == 0 or (
                100.0 * float(lesion_px) / float(leaf_px) > HEALTHY_FP_RATIO_CUTOFF_PCT
            ):
                healthy_fp += 1
    return PredictionScores(leaf_scores, lesion_scores, n_lesion, n_healthy, healthy_fp)


def _lesion_ratio_pct(label: np.ndarray) -> float:
    """Lesion share of the leaf in percent (lesion / (healthy + lesion)); 0 without leaf."""
    leaf_px = int(np.sum(label >= 1))
    if leaf_px == 0:
        return 0.0
    return 100.0 * float(np.sum(label == 2)) / float(leaf_px)


def per_sample_scores(
    pred: np.ndarray, gt: np.ndarray, full: np.ndarray
) -> list[dict[str, float | bool | None]]:
    """Per-sample lesion Dice and lesion-ratio error for subset metrics (no torch).

    ``lesion_dice`` is ``None`` for samples without GT lesion pixels, matching
    :func:`score_predictions`; ``ratio_err_pp`` is the absolute difference
    between predicted and GT lesion ratios in percentage points.
    """
    rows: list[dict[str, float | bool | None]] = []
    for pred_i, gt_i, full_i in zip(pred, gt, full, strict=True):
        has_lesion = bool(np.any(gt_i == 2))
        pred_ratio = _lesion_ratio_pct(pred_i)
        gt_ratio = _lesion_ratio_pct(gt_i)
        rows.append(
            {
                "full": bool(float(full_i) > 0.5),
                "has_lesion": has_lesion,
                "lesion_dice": binary_dice(pred_i == 2, gt_i == 2) if has_lesion else None,
                "pred_ratio_pct": pred_ratio,
                "gt_ratio_pct": gt_ratio,
                "ratio_err_pp": abs(pred_ratio - gt_ratio),
            }
        )
    return rows


def summarize_real_subset(
    rows: list[dict[str, float | bool | None]],
    tags: list[str],
    *,
    real_tag: str = REAL_SOURCE_TAG,
) -> dict[str, float | int | None]:
    """Aggregate the real-photo subset (``tag == real_tag`` and full=1).

    Returns ``real_n`` (subset size), ``real_lesion_dice`` (mean over subset
    samples with GT lesion, ``None`` if none) and ``real_ratio_mae_pp`` (mean
    absolute lesion-ratio error over the subset, ``None`` if empty).
    """
    if len(rows) != len(tags):
        raise ValueError(f"rows/tags length mismatch: {len(rows)} != {len(tags)}")
    subset = [
        row for row, tag in zip(rows, tags, strict=True) if tag == real_tag and row["full"]
    ]
    dices = [float(row["lesion_dice"]) for row in subset if row["lesion_dice"] is not None]
    errs = [float(row["ratio_err_pp"]) for row in subset]
    return {
        "real_n": len(subset),
        "real_lesion_dice": float(np.mean(dices)) if dices else None,
        "real_ratio_mae_pp": float(np.mean(errs)) if errs else None,
    }


def evaluate(
    model: object,
    loader: object,
    device: object,
    *,
    only_full: bool = True,
    tags: list[str] | None = None,
    real_tag: str = REAL_SOURCE_TAG,
) -> EvalMetrics:
    """Run evaluation; lesion Dice covers diseased full=1 samples only.

    Healthy ``full=1`` samples (no ground-truth lesion pixels) are excluded from
    ``lesion_dice`` so their empty-mask 1.0 Dice cannot inflate it; they instead
    feed ``healthy_fp_rate`` (predicted lesion ratio > 1.0% or missing leaf).

    ``tags`` (one per dataset item, in loader order, so the loader must not
    shuffle) enables the real-photo subset metrics ``real_n``,
    ``real_lesion_dice`` and ``real_ratio_mae_pp`` for items tagged
    ``real_tag``. Without ``tags`` they stay ``real_n == 0`` / ``None``.
    """
    torch = _torch()
    model.eval()
    total_loss = 0.0
    n_batches = 0
    n_total = 0
    n_lesion = 0
    n_healthy = 0
    healthy_fp = 0
    leaf_scores: list[float] = []
    lesion_scores: list[float] = []
    sample_rows: list[dict[str, float | bool | None]] = []
    sample_tags: list[str] = []
    offset = 0
    with torch.no_grad():
        for images, targets, full in loader:
            batch_n = int(full.shape[0])
            batch_tags = (
                list(tags[offset : offset + batch_n]) if tags is not None else [""] * batch_n
            )
            offset += batch_n
            images = images.to(device)
            targets = targets.to(device)
            full = full.to(device)
            logits = model(images)
            if only_full:
                mask = full > 0.5
                if not bool(mask.any()):
                    continue
                logits_sel = logits[mask]
                targets_sel = targets[mask]
                full_sel = full[mask]
                keep = mask.cpu().numpy().astype(bool).tolist()
                batch_tags = [t for t, k in zip(batch_tags, keep, strict=True) if k]
            else:
                logits_sel, targets_sel, full_sel = logits, targets, full
            total_loss += float(nd02_loss(logits_sel, targets_sel, full_sel).item())
            n_batches += 1
            pred = torch.argmax(logits_sel, dim=1).cpu().numpy()
            gt = targets_sel.cpu().numpy()
            full_np = full_sel.cpu().numpy()
            n_total += int(pred.shape[0])
            scores = score_predictions(pred, gt, full_np)
            leaf_scores.extend(scores.leaf_scores)
            lesion_scores.extend(scores.lesion_scores)
            n_lesion += scores.n_lesion
            n_healthy += scores.n_healthy
            healthy_fp += scores.healthy_fp
            if tags is not None:
                sample_rows.extend(per_sample_scores(pred, gt, full_np))
                sample_tags.extend(batch_tags)
    if n_batches == 0:
        return EvalMetrics(loss=float("nan"), leaf_dice=0.0, lesion_dice=0.0, n=0)
    real = summarize_real_subset(sample_rows, sample_tags, real_tag=real_tag)
    return EvalMetrics(
        loss=total_loss / float(n_batches),
        leaf_dice=float(np.mean(leaf_scores)) if leaf_scores else 0.0,
        lesion_dice=float(np.mean(lesion_scores)) if lesion_scores else 0.0,
        n=n_total,
        n_lesion=n_lesion,
        healthy_fp_rate=(float(healthy_fp) / float(n_healthy)) if n_healthy else 0.0,
        n_healthy=n_healthy,
        real_n=int(real["real_n"] or 0),
        real_lesion_dice=real["real_lesion_dice"],
        real_ratio_mae_pp=real["real_ratio_mae_pp"],
    )


def _make_loader(
    samples: list[Sample],
    *,
    batch_size: int,
    augment: bool,
    shuffle: bool,
    num_workers: int,
    seed: int = SEED,
    size: int = INPUT_SIZE,
    aug_preset: str = DEFAULT_AUG_PRESET,
) -> object:
    torch = _torch()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        LeafMaskDataset(
            samples, augment=augment, seed=seed, size=size, aug_preset=aug_preset
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def _device() -> object:
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_export_size(size: object) -> int:
    """Return ``size`` as int when it is a positive multiple of 32, else raise."""
    if isinstance(size, bool):
        raise TypeError(f"export size must be an integer, got {size!r}")
    try:
        value = int(str(size).strip())
    except ValueError as exc:
        raise ValueError(f"export size must be an integer, got {size!r}") from exc
    if value <= 0 or value % EXPORT_SIZE_MULTIPLE != 0:
        raise ValueError(
            f"export size must be a positive multiple of {EXPORT_SIZE_MULTIPLE} "
            f"(encoders downsample by 32), got {value}"
        )
    return value


def parse_export_sizes(text: str | None, default: int = INPUT_SIZE) -> tuple[int, ...]:
    """Parse ``--export-sizes`` (``"256,384,512"``) into unique sizes, keeping order.

    ``None`` or an empty string means just ``default`` (the checkpoint's
    training ``input_size``), which reproduces the v1 single 256 export.
    """
    if text is None or not str(text).strip():
        return (validate_export_size(default),)
    sizes: list[int] = []
    for token in str(text).split(","):
        if not token.strip():
            raise ValueError(f"empty entry in --export-sizes {text!r}")
        value = validate_export_size(token)
        if value not in sizes:
            sizes.append(value)
    return tuple(sizes)


def export_size_artifact_names(
    ckpt_role: str,
    size: int,
    *,
    base_size: int = INPUT_SIZE,
    dynamic_hw: bool = False,
) -> dict[str, str]:
    """File names for one exported resolution of a checkpoint role.

    The training resolution (``base_size``, 256) keeps the v1 names from
    :func:`export_artifact_names`; other fixed sizes get ``_<size>`` and the
    dynamic-H/W export gets ``_dynhw`` (``leaftrace_unet_384.onnx``,
    ``MODEL_MANIFEST_384.json``, ``gate_d_report_384.json`` ...).
    """
    names = export_artifact_names(ckpt_role)
    if dynamic_hw:
        tag = DYNAMIC_HW_TAG
    else:
        validate_export_size(size)
        if int(size) == int(base_size):
            return names
        tag = str(int(size))
    role = "" if ckpt_role == "best" else f"_{ckpt_role}"
    full = f"{role}_{tag}"
    return {
        "checkpoint": names["checkpoint"],
        "onnx": f"leaftrace_unet{full}.onnx",
        "int8": f"leaftrace_unet{full}_int8.onnx",
        "int8_bench": f"int8_bench{full}.json",
        "gate_d": f"gate_d_report{full}.json",
        "manifest": f"MODEL_MANIFEST{full}.json",
    }


def export_onnx(
    model: object,
    out_path: Path,
    *,
    input_size: int = INPUT_SIZE,
    dynamic_hw: bool = False,
) -> Path:
    """Export a CPU eval-mode model to ONNX with the verified export settings.

    Defaults reproduce the v1 export (fixed ``[1, 3, 256, 256]``, opset 17,
    TorchScript exporter). ``input_size`` traces another fixed resolution and
    ``dynamic_hw`` marks the input/logits H and W axes symbolic.
    """
    torch = _torch()
    size = validate_export_size(input_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, size, size, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=DYNAMIC_HW_AXES if dynamic_hw else None,
    )
    return out_path


def onnx_input_shape(model_path: Path) -> list[object]:
    """Declared ``input`` shape of an exported model as ORT reports it."""
    return list(_ort_session(model_path).get_inputs()[0].shape)


def _ort_session(model_path: Path, threads: int | None = None) -> object:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = int(threads)
    return ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def gate_d_parity(
    model: object,
    onnx_path: Path,
    samples: list[Sample],
    *,
    limit: int = GATE_D_IMAGES,
    input_size: int = INPUT_SIZE,
) -> dict[str, object]:
    """Compare PyTorch eval logits against ONNX Runtime CPU logits on real images."""
    torch = _torch()
    session = _ort_session(onnx_path)
    model.eval()
    per_image: list[dict[str, object]] = []
    max_abs = 0.0
    total_px = 0
    match_px = 0
    for sample in samples[:limit]:
        x = torch.from_numpy(normalize_rgb(load_rgb(sample.image), input_size))
        with torch.no_grad():
            logits_torch = model(x[None, ...]).cpu().numpy()
        logits_ort = np.asarray(session.run(["logits"], {"input": x[None, ...].numpy()})[0])
        diff = float(np.max(np.abs(logits_torch - logits_ort)))
        same = np.argmax(logits_torch, axis=1) == np.argmax(logits_ort, axis=1)
        match_px += int(np.sum(same))
        total_px += int(same.size)
        max_abs = max(max_abs, diff)
        per_image.append({"key": sample.key, "max_abs_diff": round(diff, 8)})
    match_rate = float(match_px) / float(total_px) if total_px else 0.0
    return {
        "input_size": int(input_size),
        "n_images": len(per_image),
        "max_abs_diff": round(max_abs, 8),
        "argmax_match_rate": round(match_rate, 8),
        "max_abs_diff_limit": GATE_D_MAX_ABS_DIFF,
        "passed": bool(max_abs <= GATE_D_MAX_ABS_DIFF and match_rate == 1.0 and per_image),
        "per_image": per_image,
    }


def benchmark_onnx(
    model_path: Path,
    *,
    warmup: int = 10,
    repeats: int = 50,
    input_size: int = INPUT_SIZE,
    threads: int | None = None,
) -> dict[str, object]:
    """Measure CPU latency percentiles and file size for an ONNX model."""
    session = _ort_session(model_path, threads)
    feed = {"input": np.zeros((1, 3, input_size, input_size), dtype=np.float32)}
    for _ in range(max(0, warmup)):
        session.run(["logits"], feed)
    samples: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        session.run(["logits"], feed)
        samples.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "model": model_path.name,
        "input_size": int(input_size),
        "size_bytes": model_path.stat().st_size,
        "size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "repeats": int(arr.size),
        "threads": threads,
    }


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Create a dynamically quantized INT8 copy of an FP32 ONNX model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    return int8_path


# ---------------------------------------------------------------------------
# Backbone web-cost table (--mode cost)
# ---------------------------------------------------------------------------

# B1 web P95 on the Cloudflare deployment, 4 threads, worse of two runs
# (docs/evidence/phase5/2026-12-05_cloudflare_deploy). ``--mode cost`` scales it
# by native ORT CPU latency ratio to B1, a rough screen only: native ORT favours
# U-Net++ less than browser wasm does, so check winners in the browser bench
# (docs/evidence/phase4/2026-12-05_backbone_cost) and on Cloudflare.
B1_WEB_P95_MS = 72.0
WEB_P95_KPI_MS = 150.0


def parse_backbone_list(text: str) -> tuple[str, ...]:
    """Parse ``--cost-backbones`` into known preset names, keeping order."""
    names: list[str] = []
    for token in str(text).split(","):
        name = token.strip()
        if not name:
            continue
        if name not in BACKBONE_PRESETS:
            raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONE_PRESETS)}")
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("no backbones given")
    return tuple(names)


def parse_thread_list(text: str) -> tuple[int, ...]:
    """Parse ``--cost-threads`` (``"1,4"``) into positive ints."""
    values: list[int] = []
    for token in str(text).split(","):
        if not token.strip():
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"thread count must be positive, got {value}")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("no thread counts given")
    return tuple(values)


def estimate_web_p95(
    cand_ms: float,
    b1_ms: float,
    *,
    b1_web_ms: float = B1_WEB_P95_MS,
) -> float:
    """Scale the measured B1 web P95 by a candidate's CPU latency ratio to B1."""
    if b1_ms <= 0:
        raise ValueError("B1 latency must be positive")
    return round(b1_web_ms * float(cand_ms) / float(b1_ms), 1)


def count_macs(model: object, input_size: int = INPUT_SIZE) -> int:
    """Multiply-accumulates for one forward pass (torch FLOP counter / 2)."""
    torch = _torch()
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(x)
    return int(counter.get_total_flops() // 2)


def run_cost(args: argparse.Namespace) -> dict[str, object]:
    """Params, MACs, ONNX size/parity and ORT CPU latency per backbone preset.

    Random-init weights (latency and size do not depend on the weights), fixed
    ``[1, 3, 256, 256]`` input, same export settings as ``export``. Needs no data.
    """
    torch = _torch()
    out_dir = Path(args.out_dir) / "cost"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = parse_backbone_list(getattr(args, "cost_backbones", ",".join(BACKBONE_PRESETS)))
    threads = parse_thread_list(getattr(args, "cost_threads", "1,4"))
    if DEFAULT_BACKBONE not in names:
        names = (DEFAULT_BACKBONE, *names)
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((1, 3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)

    rows: list[dict[str, object]] = []
    for name in names:
        arch, encoder = BACKBONE_PRESETS[name]
        torch.manual_seed(SEED)
        model = build_model(pretrained=False, arch=arch, encoder=encoder).eval()
        params = int(sum(p.numel() for p in model.parameters()))
        macs = count_macs(model)
        onnx_path = export_onnx(model, out_dir / f"cost_{name}.onnx")
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).cpu().numpy()
        got = np.asarray(_ort_session(onnx_path).run(["logits"], {"input": x})[0])
        row: dict[str, object] = {
            "backbone": name,
            "arch": arch,
            "encoder": encoder,
            "params_m": round(params / 1e6, 3),
            "gmacs_256": round(macs / 1e9, 3),
            "onnx_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
            "onnx_sha256": sha256_file(onnx_path),
            "parity_max_abs_diff": round(float(np.max(np.abs(ref - got))), 8),
            "parity_argmax_match": bool(
                np.array_equal(np.argmax(ref, axis=1), np.argmax(got, axis=1))
            ),
        }
        for t in threads:
            bench = benchmark_onnx(onnx_path, warmup=5, repeats=30, threads=t)
            row[f"cpu_p50_ms_t{t}"] = bench["p50_ms"]
            row[f"cpu_p95_ms_t{t}"] = bench["p95_ms"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    ref_t = max(threads)
    b1_row = next(row for row in rows if row["backbone"] == DEFAULT_BACKBONE)
    b1_ms = float(b1_row[f"cpu_p95_ms_t{ref_t}"])
    for row in rows:
        est = estimate_web_p95(float(row[f"cpu_p95_ms_t{ref_t}"]), b1_ms)
        row["ratio_to_b1"] = round(float(row[f"cpu_p95_ms_t{ref_t}"]) / b1_ms, 2)
        row["web_p95_est_ms"] = est
        row["web_kpi_ok"] = bool(est <= WEB_P95_KPI_MS)
    report = {
        "stage": "cost",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "input_size": INPUT_SIZE,
        "opset_version": OPSET_VERSION,
        "threads": list(threads),
        "web_estimate": {
            "b1_web_p95_ms": B1_WEB_P95_MS,
            "kpi_ms": WEB_P95_KPI_MS,
            "scaled_by": f"cpu_p95_ms_t{ref_t} ratio to b1",
        },
        "torch": str(getattr(torch, "__version__", "")),
        "cpu_count": os.cpu_count(),
        "rows": rows,
    }
    _write_json(out_dir / "cost_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Seeding and determinism
# ---------------------------------------------------------------------------


def set_seed(seed: int, *, torch_module: object | None = None) -> dict[str, object]:
    """Seed Python ``random``, NumPy's global RNG and (when available) torch.

    ``torch_module`` lets callers pass the torch module they already imported
    (or a stand-in in tests). When it is ``None`` torch is imported lazily and
    silently skipped if missing, so this works on CPU-only machines.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch = torch_module
    if torch is None:
        try:
            import torch  # type: ignore[no-redef]
        except ImportError:
            torch = None
    info: dict[str, object] = {"seed": seed, "torch_seeded": False}
    if torch is not None:
        torch.manual_seed(seed)
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.manual_seed_all(seed)
        info["torch_seeded"] = True
    return info


def set_torch_determinism(
    torch: object, enabled: bool | dict[str, bool]
) -> dict[str, bool]:
    """Switch cuDNN / deterministic-algorithm flags and return the previous state.

    ``enabled=True`` sets ``cudnn.deterministic=True``, ``cudnn.benchmark=False``
    and ``use_deterministic_algorithms(True, warn_only=True)`` (ops without a
    deterministic kernel warn instead of failing). Passing the returned dict
    back restores the earlier flags, so Gate B does not change how the
    following ``train`` stage runs in ``--mode all``.
    """
    cudnn = torch.backends.cudnn
    previous = {
        "cudnn_deterministic": bool(cudnn.deterministic),
        "cudnn_benchmark": bool(cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    }
    if isinstance(enabled, dict):
        target = dict(previous)
        target.update({k: bool(v) for k, v in enabled.items()})
    elif enabled:
        target = {
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "deterministic_algorithms": True,
            "warn_only": True,
        }
    else:
        target = {
            "cudnn_deterministic": False,
            "cudnn_benchmark": previous["cudnn_benchmark"],
            "deterministic_algorithms": False,
            "warn_only": False,
        }
    cudnn.deterministic = target["cudnn_deterministic"]
    cudnn.benchmark = target["cudnn_benchmark"]
    torch.use_deterministic_algorithms(
        target["deterministic_algorithms"], warn_only=target["warn_only"]
    )
    return previous


# ---------------------------------------------------------------------------
# Checkpoint selection (pure, torch-free)
# ---------------------------------------------------------------------------

_TIE_EPS = 1e-12


def resolve_select_metric(requested: str, real_n: int) -> tuple[str, bool]:
    """Return ``(effective_metric, fell_back)``.

    ``real_dice`` falls back to ``val_dice`` when the devval split has no
    real-photo (``ds16``) full=1 samples, e.g. mini or test packages.
    """
    if requested not in SELECT_METRICS:
        raise ValueError(f"unknown select metric {requested!r}; expected {SELECT_METRICS}")
    if requested == "real_dice" and int(real_n) <= 0:
        return "val_dice", True
    return requested, False


def _num(record: dict[str, object], key: str, missing: float) -> float:
    """Read a numeric record field; ``None``/NaN/absent become ``missing``."""
    value = record.get(key)
    if value is None:
        return missing
    fval = float(value)  # type: ignore[arg-type]
    return missing if math.isnan(fval) else fval


def _prefer_lower(cand: float, cur: float) -> bool | None:
    """True if ``cand`` is lower, False if higher, None when equal."""
    if abs(cand - cur) <= _TIE_EPS or cand == cur:
        return None
    return cand < cur


def should_replace_best(
    current: dict[str, object] | None,
    candidate: dict[str, object],
    metric: str = "real_dice",
    mcid: float = SELECT_MCID,
    max_healthy_fp: float = SELECT_MAX_HEALTHY_FP,
    peak_real_dice: float | None = None,
) -> bool:
    """Decide whether ``candidate`` epoch metrics should replace the current best.

    Records are dicts with ``epoch``, ``val_lesion_dice``, ``val_loss``,
    ``real_lesion_dice``, ``real_ratio_mae_pp`` and ``devval_healthy_fp_rate``.

    * ``metric="val_dice"``: strictly higher ``val_lesion_dice`` wins (the v1 rule).
    * ``metric="real_dice"``:

      1. A candidate whose ``devval_healthy_fp_rate`` exceeds ``max_healthy_fp``
         never replaces a current best that passes; a passing candidate always
         replaces a failing current best. When neither passes (no valid epoch
         yet) the ranking below still applies so a fallback ``best.pt`` exists.
      2. ``real_lesion_dice`` difference of at least ``mcid`` decides.
      3. Otherwise (``|delta| < mcid``) tie-break in order: lower
         ``real_ratio_mae_pp``, lower ``devval_healthy_fp_rate``, lower
         ``val_loss``, then the later epoch.
    """
    if current is None:
        return True
    if metric == "val_dice":
        return _num(candidate, "val_lesion_dice", -1.0) > _num(current, "val_lesion_dice", -1.0)
    if metric != "real_dice":
        raise ValueError(f"unknown select metric {metric!r}; expected {SELECT_METRICS}")

    inf = float("inf")
    cand_fp = _num(candidate, "devval_healthy_fp_rate", inf)
    cur_fp = _num(current, "devval_healthy_fp_rate", inf)
    cand_ok = cand_fp <= max_healthy_fp + _TIE_EPS
    cur_ok = cur_fp <= max_healthy_fp + _TIE_EPS
    if cand_ok != cur_ok:
        return cand_ok

    cand_dice = _num(candidate, "real_lesion_dice", -inf)
    cur_dice = _num(current, "real_lesion_dice", -inf)
    if (
        cand_ok
        and cur_ok
        and peak_real_dice is not None
        and math.isfinite(peak_real_dice)
        and cand_dice <= peak_real_dice - mcid + _TIE_EPS
    ):
        return False

    delta = cand_dice - cur_dice
    if math.isnan(delta):  # both missing -> treat as tie
        delta = 0.0
    if delta >= mcid - _TIE_EPS:
        return True
    if delta <= -mcid + _TIE_EPS:
        return False

    for key in ("real_ratio_mae_pp", "devval_healthy_fp_rate", "val_loss"):
        verdict = _prefer_lower(_num(candidate, key, inf), _num(current, key, inf))
        if verdict is not None:
            return verdict
    return _num(candidate, "epoch", 0.0) > _num(current, "epoch", 0.0)


def epoch_record(epoch: int, metrics: EvalMetrics) -> dict[str, object]:
    """Build the per-epoch record used by selection, history and checkpoints."""
    return {
        "epoch": int(epoch),
        "val_loss": _round_opt(metrics.loss),
        "val_lesion_dice": round(float(metrics.lesion_dice), 6),
        "val_leaf_dice": round(float(metrics.leaf_dice), 6),
        "real_n": int(metrics.real_n),
        "real_lesion_dice": _round_opt(metrics.real_lesion_dice),
        "real_ratio_mae_pp": _round_opt(metrics.real_ratio_mae_pp),
        "devval_healthy_fp_rate": round(float(metrics.devval_healthy_fp_rate), 6),
        "devval_healthy_n": int(metrics.n_healthy),
    }


class TrainProgress:
    """Epoch bookkeeping: val-Dice best and patience, selection best, epochs run.

    Early stopping keeps the v1 rule (patience counts epochs without a strictly
    higher ``val_lesion_dice``), so the training trajectory is unchanged by the
    choice of ``select_metric``; only which epoch lands in ``best.pt`` differs.
    """

    def __init__(
        self,
        *,
        select_metric: str,
        patience: int,
        requested_metric: str | None = None,
        fallback: bool = False,
        real_n: int = 0,
        mcid: float = SELECT_MCID,
        max_healthy_fp: float = SELECT_MAX_HEALTHY_FP,
        epochs_run: int = 0,
        best_val: float = -1.0,
        best_val_epoch: int = 0,
        bad: int = 0,
        selected: dict[str, object] | None = None,
        n_replacements: int = 0,
        best_real_dice: float | None = None,
    ) -> None:
        self.select_metric = select_metric
        self.requested_metric = requested_metric or select_metric
        self.fallback = bool(fallback)
        self.real_n = int(real_n)
        self.patience = int(patience)
        self.mcid = float(mcid)
        self.max_healthy_fp = float(max_healthy_fp)
        self.epochs_run = int(epochs_run)
        self.best_val = float(best_val)
        self.best_val_epoch = int(best_val_epoch)
        self.bad = int(bad)
        self.selected = dict(selected) if selected else None
        self.n_replacements = int(n_replacements)
        self.best_real_dice = (
            float(best_real_dice)
            if best_real_dice is not None
            else self._passing_real_dice(self.selected)
        )

    def _passing_real_dice(self, record: dict[str, object] | None) -> float | None:
        if not record:
            return None
        fp = _num(record, "devval_healthy_fp_rate", float("inf"))
        if fp > self.max_healthy_fp + _TIE_EPS:
            return None
        dice = _num(record, "real_lesion_dice", float("-inf"))
        return dice if math.isfinite(dice) else None

    def update(self, record: dict[str, object]) -> tuple[bool, bool]:
        """Register one finished epoch; return ``(val_improved, best_replaced)``."""
        self.epochs_run = int(record["epoch"])  # type: ignore[arg-type]
        val_dice = _num(record, "val_lesion_dice", -1.0)
        val_improved = val_dice > self.best_val
        if val_improved:
            self.best_val = val_dice
            self.best_val_epoch = self.epochs_run
            self.bad = 0
        else:
            self.bad += 1
        passing_dice = self._passing_real_dice(record)
        if passing_dice is not None:
            self.best_real_dice = (
                passing_dice
                if self.best_real_dice is None
                else max(self.best_real_dice, passing_dice)
            )
        replaced = should_replace_best(
            self.selected,
            record,
            metric=self.select_metric,
            mcid=self.mcid,
            max_healthy_fp=self.max_healthy_fp,
            peak_real_dice=self.best_real_dice,
        )
        if replaced:
            self.selected = dict(record)
            self.n_replacements += 1
        return val_improved, replaced

    @property
    def should_stop(self) -> bool:
        return self.bad >= self.patience

    def state_dict(self) -> dict[str, object]:
        return {
            "epochs_run": self.epochs_run,
            "best_val": self.best_val,
            "best_val_epoch": self.best_val_epoch,
            "bad": self.bad,
            "selected": self.selected,
            "n_replacements": self.n_replacements,
            "best_real_dice": self.best_real_dice,
        }

    def load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Restore counters from a ``last.pt`` dict (new or v1 layout)."""
        state = checkpoint.get("progress")
        if isinstance(state, dict):
            self.epochs_run = int(state.get("epochs_run", 0))
            self.best_val = float(state.get("best_val", -1.0))
            self.best_val_epoch = int(state.get("best_val_epoch", 0))
            self.bad = int(state.get("bad", 0))
            selected = state.get("selected")
            self.selected = dict(selected) if isinstance(selected, dict) else None
            self.n_replacements = int(state.get("n_replacements", 0))
            saved_peak = state.get("best_real_dice")
            self.best_real_dice = (
                float(saved_peak)
                if isinstance(saved_peak, (int, float))
                else self._passing_real_dice(self.selected)
            )
            return
        self.epochs_run = int(checkpoint.get("ep", 0))  # type: ignore[arg-type]
        self.best_val = float(checkpoint.get("best", -1.0))  # type: ignore[arg-type]
        self.bad = int(checkpoint.get("bad", 0))  # type: ignore[arg-type]

    def selection_block(self) -> dict[str, object]:
        """Selection summary written to train_report.json, best.pt and the manifest."""
        sel = self.selected or {}
        fp = sel.get("devval_healthy_fp_rate")
        return {
            "metric": self.select_metric,
            "requested_metric": self.requested_metric,
            "fallback_to_val_dice": self.fallback,
            "real_n": self.real_n,
            "mcid": self.mcid,
            "max_healthy_fp": self.max_healthy_fp,
            "best_epoch": sel.get("epoch"),
            "best_real_lesion_dice": sel.get("real_lesion_dice"),
            "best_real_ratio_mae_pp": sel.get("real_ratio_mae_pp"),
            "best_devval_lesion_dice": sel.get("val_lesion_dice"),
            "devval_healthy_fp_rate": fp,
            "devval_healthy_n": sel.get("devval_healthy_n"),
            "healthy_gate_passed": (
                None if fp is None else bool(float(fp) <= self.max_healthy_fp + _TIE_EPS)
            ),
            "best_val_loss": sel.get("val_loss"),
            "n_replacements": self.n_replacements,
            "best_val_dice_epoch": self.best_val_epoch,
            "best_val_dice": round(self.best_val, 6),
        }


def build_train_report(
    progress: TrainProgress,
    *,
    max_epochs: int,
    devval_full1_count: int,
    train_count: int,
    out_dir: Path,
) -> dict[str, object]:
    """Assemble train_report.json; ``epochs_run`` is the last epoch actually run."""
    return {
        "stage": "train",
        "best_devval_lesion_dice": round(progress.best_val, 6),
        "devval_full1_count": int(devval_full1_count),
        "train_count": int(train_count),
        "epochs_run": int(progress.epochs_run),
        "epochs_max": int(max_epochs),
        "early_stopped": bool(progress.should_stop and progress.epochs_run < max_epochs),
        "history_csv": str(out_dir / "train_history.csv"),
        "best_pt": str(out_dir / CHECKPOINT_FILES["best"]),
        "best_val_dice_pt": str(out_dir / CHECKPOINT_FILES["best_val_dice"]),
        "last_pt": str(out_dir / CHECKPOINT_FILES["last"]),
        "selection": progress.selection_block(),
    }


def history_row(
    record: dict[str, object],
    *,
    train_loss: float,
    lr: float,
    elapsed_s: float,
    val_improved: bool,
    replaced: bool,
) -> list[object]:
    """Return one ``train_history.csv`` row in :data:`HISTORY_COLUMNS` order."""

    def cell(value: object) -> object:
        return "" if value is None else value

    return [
        record["epoch"],
        round(float(train_loss), 6),
        cell(record["val_loss"]),
        record["val_lesion_dice"],
        record["val_leaf_dice"],
        round(float(lr), 8),
        round(float(elapsed_s), 2),
        cell(record["real_lesion_dice"]),
        cell(record["real_ratio_mae_pp"]),
        record["real_n"],
        record["devval_healthy_fp_rate"],
        record["devval_healthy_n"],
        int(bool(val_improved)),
        int(bool(replaced)),
    ]


def _prepare_history(history_path: Path, resume: bool) -> bool:
    """Return True when a fresh history (with header) must be written.

    On resume, an existing file with a different header (v1 layout) is moved
    to ``train_history.prev.csv`` instead of mixing column layouts.
    """
    if not resume or not history_path.is_file():
        return True
    with history_path.open(newline="", encoding="utf-8") as fp:
        header = next(csv.reader(fp), [])
    if tuple(header) == HISTORY_COLUMNS:
        return False
    history_path.replace(history_path.with_name("train_history.prev.csv"))
    return True


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def run_smoke(args: argparse.Namespace) -> dict[str, object]:
    """Random-init encoder -> ONNX export -> ORT parity, size and SHA."""
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    arch, encoder = args_backbone(args)
    model = build_model(pretrained=False, arch=arch, encoder=encoder).eval()
    onnx_path = export_onnx(model, out_dir / "smoke_unet.onnx")

    x = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    with torch.no_grad():
        logits_torch = model(x).cpu().numpy()
    logits_ort = np.asarray(
        _ort_session(onnx_path).run(["logits"], {"input": x.numpy()})[0],
    )
    max_abs = float(np.max(np.abs(logits_torch - logits_ort)))
    mask_same = bool(
        np.array_equal(np.argmax(logits_torch, axis=1), np.argmax(logits_ort, axis=1))
    )
    size_bytes = onnx_path.stat().st_size
    report = {
        "stage": "smoke",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "arch": arch,
        "encoder": encoder,
        "encoder_weights": None,
        "opset_version": OPSET_VERSION,
        "export_dynamo": False,
        "onnx_file": onnx_path.name,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "sha256": sha256_file(onnx_path),
        "max_abs_diff": round(max_abs, 8),
        "mask_same": mask_same,
        "passed": bool(mask_same and max_abs <= 1e-3),
    }
    _write_json(out_dir / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def run_gate_b(args: argparse.Namespace) -> dict[str, object]:
    """Overfit 32 full=1 samples and assert the loss/Dice sanity thresholds.

    Reproducibility: every RNG (Python, NumPy, torch CPU/CUDA) is reseeded with
    ``args.seed`` right before the model is built, the loader uses its own
    seeded generator, and cuDNN / deterministic-algorithm flags are switched on
    for the duration of the stage and restored afterwards. ``--gate-b-steps``
    (default :data:`GATE_B_STEPS`) sets the optimizer step count.
    """
    torch = _torch()
    out_dir = Path(args.out_dir)
    steps_target = int(getattr(args, "gate_b_steps", GATE_B_STEPS) or GATE_B_STEPS)
    if steps_target < 1:
        raise ValueError(f"--gate-b-steps must be >= 1, got {steps_target}")
    samples = discover_samples(args.data_root, exclude=tuple(args.exclude or ()))
    train_pool, _ = split_train_dev(samples, dev_fraction=args.dev_fraction, seed=args.seed)
    pool = [
        s
        for s in train_pool
        if s.full == 1 and has_lesion_pixels(s.mask)
    ][:GATE_B_SAMPLES]
    if len(pool) < GATE_B_SAMPLES:
        raise RuntimeError(
            f"Gate B needs {GATE_B_SAMPLES} full=1 samples with lesion pixels, "
            f"found {len(pool)} in {args.data_root}"
        )

    previous_flags = set_torch_determinism(torch, True)
    try:
        seed_info = set_seed(args.seed, torch_module=torch)
        device = _device()
        arch, encoder = args_backbone(args)
        model = build_model(pretrained=False, arch=arch, encoder=encoder).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=GATE_B_LR)
        loader = _make_loader(
            pool,
            batch_size=min(args.batch_size, 8),
            augment=False,
            shuffle=True,
            num_workers=args.num_workers,
            seed=args.seed,
        )

        losses: list[float] = []
        step = 0
        model.train()
        while step < steps_target:
            for images, targets, full in loader:
                if step >= steps_target:
                    break
                images, targets, full = images.to(device), targets.to(device), full.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = nd02_loss(model(images), targets, full)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                step += 1

        final_loss = float(np.mean(losses[-10:])) if losses else float("inf")
        metrics = evaluate(
            model,
            _make_loader(
                pool, batch_size=args.batch_size, augment=False, shuffle=False,
                num_workers=args.num_workers, seed=args.seed,
            ),
            device,
            only_full=True,
        )
    finally:
        set_torch_determinism(torch, previous_flags)

    report = {
        "stage": "gate_b",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "backbone": str(getattr(args, "backbone", None) or DEFAULT_BACKBONE),
        "arch": arch,
        "encoder": encoder,
        "n_samples": len(pool),
        "steps": step,
        "steps_requested": steps_target,
        "steps_v1": GATE_B_STEPS_V1,
        "lr": GATE_B_LR,
        "optimizer": "AdamW",
        "seed": int(args.seed),
        "torch_seeded": bool(seed_info.get("torch_seeded")),
        "deterministic_kernels": True,
        "final_loss": round(final_loss, 6),
        "loss_limit": GATE_B_MAX_LOSS,
        "lesion_dice": round(metrics.lesion_dice, 6),
        "lesion_dice_min": GATE_B_MIN_LESION_DICE,
        "leaf_dice": round(metrics.leaf_dice, 6),
        "n_lesion": metrics.n_lesion,
        "healthy_fp_rate": round(metrics.healthy_fp_rate, 6),
        "passed": bool(
            final_loss <= GATE_B_MAX_LOSS and metrics.lesion_dice >= GATE_B_MIN_LESION_DICE
        ),
    }
    _write_json(out_dir / "gate_b_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def run_train(args: argparse.Namespace) -> dict[str, object]:
    """ND-02 partial-supervision training with best/best_val_dice/last checkpoints.

    Each epoch evaluates devval full=1 once and derives both the v1 metrics
    and the real-photo (``ds16``) subset metrics plus the healthy-leaf
    false-positive rate. ``best.pt`` follows ``--select-metric`` through
    :func:`should_replace_best`; ``best_val_dice.pt`` keeps the strictly best
    ``val_lesion_dice`` (the v1 ``best.pt`` rule) and ``last.pt`` the latest
    epoch. Early stopping still counts epochs without a val-Dice improvement.
    """
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed, torch_module=torch)

    samples = discover_samples(args.data_root, exclude=tuple(args.exclude or ()))
    train_samples, dev_samples = split_train_dev(
        samples, dev_fraction=args.dev_fraction, seed=args.seed
    )
    dev_full = [s for s in dev_samples if s.full == 1]
    if not train_samples:
        raise RuntimeError(f"No training samples found under {args.data_root}")
    base_train_count = len(train_samples)
    real_repeat = int(getattr(args, "real_repeat", 1))
    train_samples = repeat_real_samples(train_samples, real_repeat)
    real_train_n = sum(
        1 for s in train_samples if s.full == 1 and sample_tag(s) == REAL_SOURCE_TAG
    )
    loss_name = str(getattr(args, "loss", "nd02"))
    loss_fn = train_loss_fn(loss_name)
    aug_preset = str(getattr(args, "aug_preset", DEFAULT_AUG_PRESET))
    if aug_preset not in AUG_PRESETS:
        raise ValueError(f"unknown aug preset {aug_preset!r}; choose from {AUG_PRESETS}")
    print(
        f"train samples {base_train_count} -> {len(train_samples)} "
        f"(real ds16 rows {real_train_n}, repeat {real_repeat}), "
        f"loss {loss_name}, aug {aug_preset}",
        flush=True,
    )
    if not dev_full:
        raise RuntimeError("No devval full=1 samples available for checkpoint selection")

    dev_tags = [sample_tag(s) for s in dev_full]
    real_n_dev = sum(1 for tag in dev_tags if tag == REAL_SOURCE_TAG)
    requested_metric = getattr(args, "select_metric", DEFAULT_SELECT_METRIC)
    select_metric, fallback = resolve_select_metric(requested_metric, real_n_dev)
    if fallback:
        print(
            f"select-metric {requested_metric} needs {REAL_SOURCE_TAG} devval samples; "
            "none found, falling back to val_dice",
            flush=True,
        )
    progress = TrainProgress(
        select_metric=select_metric,
        requested_metric=requested_metric,
        fallback=fallback,
        real_n=real_n_dev,
        patience=args.patience,
        mcid=float(getattr(args, "select_mcid", SELECT_MCID)),
        max_healthy_fp=float(getattr(args, "select_max_healthy_fp", SELECT_MAX_HEALTHY_FP)),
    )

    train_size = validate_export_size(getattr(args, "train_size", INPUT_SIZE))
    device = _device()
    arch, encoder = args_backbone(args)
    model = build_model(pretrained=True, arch=arch, encoder=encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = _make_loader(
        train_samples,
        batch_size=args.batch_size,
        augment=True,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
        size=train_size,
        aug_preset=aug_preset,
    )
    dev_loader = _make_loader(
        dev_full,
        batch_size=args.batch_size,
        augment=False,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
        size=train_size,
    )

    last_path = out_dir / CHECKPOINT_FILES["last"]
    best_path = out_dir / CHECKPOINT_FILES["best"]
    best_val_path = out_dir / CHECKPOINT_FILES["best_val_dice"]
    if args.resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        check_resume_compatible(
            checkpoint,
            arch=arch,
            encoder=encoder,
            train_size=train_size,
            loss=loss_name,
            real_repeat=real_repeat,
            aug_preset=aug_preset,
            seed=args.seed,
            select_metric=select_metric,
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        progress.load_checkpoint(checkpoint)
        restore_schedule_state(
            checkpoint, scheduler, scaler, epochs_run=progress.epochs_run
        )

    history_path = out_dir / "train_history.csv"
    new_history = _prepare_history(history_path, bool(args.resume))
    with history_path.open("w" if new_history else "a", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if new_history:
            writer.writerow(list(HISTORY_COLUMNS))
        fp.flush()
        for epoch in range(progress.epochs_run, args.epochs):
            t_epoch = time.perf_counter()
            model.train()
            train_loader.dataset.set_epoch(epoch)
            running = 0.0
            n_batches = 0
            for images, targets, full in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                full = full.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = loss_fn(model(images), targets, full)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.item())
                n_batches += 1
            scheduler.step()

            train_loss = running / float(max(1, n_batches))
            metrics = evaluate(model, dev_loader, device, only_full=True, tags=dev_tags)
            record = epoch_record(epoch + 1, metrics)
            val_improved, replaced = progress.update(record)
            elapsed = time.perf_counter() - t_epoch
            writer.writerow(
                history_row(
                    record,
                    train_loss=train_loss,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    elapsed_s=elapsed,
                    val_improved=val_improved,
                    replaced=replaced,
                )
            )
            fp.flush()

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best": progress.best_val,
                "bad": progress.bad,
                "ep": epoch + 1,
                "arch": arch,
                "encoder": encoder,
                "input_size": train_size,
                "loss": loss_name,
                "aug_preset": aug_preset,
                "real_repeat": real_repeat,
                "classes": NUM_CLASSES,
                "seed": args.seed,
                "val_lesion_dice": record["val_lesion_dice"],
                "select_metric": select_metric,
                "real_dice": record["real_lesion_dice"],
                "real_dice_n": record["real_n"],
                "epoch_metrics": record,
                "progress": progress.state_dict(),
            }
            if val_improved:
                torch.save({**checkpoint, "checkpoint_role": "best_val_dice"}, best_val_path)
            if replaced:
                torch.save(
                    {
                        **checkpoint,
                        "checkpoint_role": "best",
                        "selection": progress.selection_block(),
                    },
                    best_path,
                )
            torch.save({**checkpoint, "checkpoint_role": "last"}, last_path)

            print(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train_loss": round(train_loss, 6),
                        "val_lesion_dice": record["val_lesion_dice"],
                        "real_lesion_dice": record["real_lesion_dice"],
                        "real_ratio_mae_pp": record["real_ratio_mae_pp"],
                        "devval_healthy_fp_rate": record["devval_healthy_fp_rate"],
                        "best_val_dice": round(progress.best_val, 6),
                        "best_epoch": (progress.selected or {}).get("epoch"),
                        "bad_epochs": progress.bad,
                    },
                    ensure_ascii=False,
                )
            )
            if progress.should_stop:
                print(f"Early stopping at epoch {epoch + 1} (patience={args.patience})")
                break

    report = build_train_report(
        progress,
        max_epochs=args.epochs,
        devval_full1_count=len(dev_full),
        train_count=len(train_samples),
        out_dir=out_dir,
    )
    report["args"] = {key: value for key, value in sorted(vars(args).items())}
    report["argv"] = list(sys.argv)
    report["base_train_count"] = base_train_count
    report["real_train_rows"] = real_train_n
    report["arch"] = arch
    report["encoder"] = encoder
    report["loss"] = loss_name
    report["aug_preset"] = aug_preset
    report["train_size"] = train_size
    _write_json(out_dir / "train_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _write_pip_freeze(out_dir: Path) -> Path:
    path = out_dir / "pip_freeze.txt"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        text = proc.stdout
    except OSError:
        text = ""
    path.write_text(text, encoding="utf-8")
    return path


def _upload_to_hub(path: Path, repo_id: str) -> dict[str, object]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required for --upload-hf-repo")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, exist_ok=True)
    info = api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo_id)
    return {"repo": repo_id, "file": path.name, "commit_oid": str(getattr(info, "oid", info))}


def export_artifact_names(ckpt_role: str) -> dict[str, str]:
    """Output file names for an exported checkpoint role.

    ``best`` keeps the v1 names (``leaftrace_unet.onnx``, ``MODEL_MANIFEST.json``
    ...); other roles get a ``_<role>`` suffix so comparison exports never
    overwrite the selected model.
    """
    if ckpt_role not in CHECKPOINT_FILES:
        raise ValueError(f"unknown checkpoint {ckpt_role!r}; expected {tuple(CHECKPOINT_FILES)}")
    suffix = "" if ckpt_role == "best" else f"_{ckpt_role}"
    return {
        "checkpoint": CHECKPOINT_FILES[ckpt_role],
        "onnx": f"leaftrace_unet{suffix}.onnx",
        "int8": f"leaftrace_unet{suffix}_int8.onnx",
        "int8_bench": f"int8_bench{suffix}.json",
        "gate_d": f"gate_d_report{suffix}.json",
        "manifest": f"MODEL_MANIFEST{suffix}.json",
    }


def _load_selection(out_dir: Path, checkpoint: dict[str, object]) -> dict[str, object] | None:
    """Selection block from train_report.json (final), else from the checkpoint."""
    report_path = out_dir / "train_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
        selection = report.get("selection") if isinstance(report, dict) else None
        if isinstance(selection, dict):
            return selection
    selection = checkpoint.get("selection")
    return selection if isinstance(selection, dict) else None


def _export_artifact(
    model: object,
    *,
    out_dir: Path,
    names: dict[str, str],
    input_size: int,
    dynamic_hw: bool,
    check_sizes: tuple[int, ...],
    gate_d_samples: list[Sample],
    quantize: bool,
) -> dict[str, object]:
    """Export one ONNX file, run Gate D / bench at ``check_sizes``, optional INT8."""
    onnx_path = export_onnx(
        model, out_dir / names["onnx"], input_size=input_size, dynamic_hw=dynamic_hw
    )
    per_size = {
        str(size): gate_d_parity(
            model, onnx_path, gate_d_samples, limit=GATE_D_IMAGES, input_size=size
        )
        for size in check_sizes
    }
    if len(per_size) == 1:
        gate_d = dict(next(iter(per_size.values())))
    else:
        gate_d = {
            "input_sizes": [int(size) for size in check_sizes],
            "max_abs_diff": max(float(r["max_abs_diff"]) for r in per_size.values()),
            "argmax_match_rate": min(float(r["argmax_match_rate"]) for r in per_size.values()),
            "max_abs_diff_limit": GATE_D_MAX_ABS_DIFF,
            "passed": all(bool(r["passed"]) for r in per_size.values()),
            "per_size": per_size,
        }
    gate_d.update(
        {
            "stage": "gate_d",
            "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "onnx_file": onnx_path.name,
        }
    )
    if dynamic_hw or input_size != INPUT_SIZE:
        gate_d["dynamic_hw"] = bool(dynamic_hw)
    _write_json(out_dir / names["gate_d"], gate_d)

    benches = {str(size): benchmark_onnx(onnx_path, input_size=size) for size in check_sizes}
    fp32_bench = benches[str(check_sizes[0])]
    int8_info: dict[str, object] | None = None
    if quantize:
        int8_path = quantize_int8(onnx_path, out_dir / names["int8"])
        int8_bench = benchmark_onnx(int8_path, input_size=check_sizes[0])
        int8_info = {
            "file": int8_path.name,
            "sha256": sha256_file(int8_path),
            "quantization": "onnxruntime.quantization.quantize_dynamic (QInt8, default op types)",
            "bench": int8_bench,
            "speedup_p50": round(fp32_bench["p50_ms"] / max(1e-9, int8_bench["p50_ms"]), 4),
            "size_ratio": round(int8_bench["size_mb"] / max(1e-9, fp32_bench["size_mb"]), 4),
        }
        _write_json(out_dir / names["int8_bench"], int8_info)
    return {
        "onnx_path": onnx_path,
        "gate_d": gate_d,
        "bench_fp32": fp32_bench,
        "bench_by_size": benches,
        "int8": int8_info,
    }


def run_export(args: argparse.Namespace) -> dict[str, object]:
    """Checkpoint (default best.pt) -> ONNX -> Gate D parity, optional INT8, manifest.

    Without ``--export-sizes`` / ``--export-dynamic-hw`` this writes exactly the
    v1 files (``leaftrace_unet.onnx``, ``gate_d_report.json``,
    ``MODEL_MANIFEST.json`` ...). Each extra size adds its own ``_<size>`` set,
    and the return value is the manifest of the first requested export.
    """
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_role = getattr(args, "export_ckpt", "best") or "best"
    names = export_artifact_names(ckpt_role)
    ckpt_path = out_dir / names["checkpoint"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{names['checkpoint']} not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_size = validate_export_size(checkpoint.get("input_size", INPUT_SIZE))
    sizes = parse_export_sizes(getattr(args, "export_sizes", None), default=base_size)
    dynamic_hw = bool(getattr(args, "export_dynamic_hw", False))

    arch, encoder = checkpoint_backbone(checkpoint)
    model = build_model(pretrained=False, arch=arch, encoder=encoder)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    # The run's own seed, so a seed-20261128 checkpoint exported without --seed is
    # still labelled (and split) as 20261128.
    seed = checkpoint_seed(checkpoint, args.seed)

    samples = discover_samples(args.data_root, exclude=tuple(args.exclude or ()))
    train_pool, dev_pool = split_train_dev(
        samples, dev_fraction=args.dev_fraction, seed=seed
    )
    gate_d_pool = [s for s in dev_pool + train_pool if s.full == 1]
    ds16 = [
        s
        for s in train_pool
        if s.full == 1 and (s.source_type == "ds16" or "ds16" in s.key.lower())
    ]
    ordered: list[Sample] = []
    for sample in gate_d_pool[:GATE_D_IMAGES] + ds16[:GATE_D_IMAGES]:
        if sample not in ordered:
            ordered.append(sample)
    if not ordered:
        raise RuntimeError(
            "Gate D needs at least one full=1 image in devval or a ds16 folder; "
            f"none found under {args.data_root}"
        )

    plan: list[tuple[int, bool, tuple[int, ...]]] = [(size, False, (size,)) for size in sizes]
    if dynamic_hw:
        plan.append((base_size, True, sizes))

    gate_b_report = out_dir / "gate_b_report.json"
    gate_b = (
        json.loads(gate_b_report.read_text(encoding="utf-8"))
        if gate_b_report.is_file()
        else None
    )
    pip_freeze = _write_pip_freeze(out_dir)

    manifests: list[dict[str, object]] = []
    index_rows: list[dict[str, object]] = []
    for size, is_dynamic, check_sizes in plan:
        size_names = export_size_artifact_names(
            ckpt_role, size, base_size=base_size, dynamic_hw=is_dynamic
        )
        art = _export_artifact(
            model,
            out_dir=out_dir,
            names=size_names,
            input_size=size,
            dynamic_hw=is_dynamic,
            check_sizes=check_sizes,
            gate_d_samples=ordered,
            quantize=bool(args.quantize_int8),
        )
        onnx_path = _as_path(art["onnx_path"])

        hf_info: dict[str, object] | None = None
        if args.upload_hf_repo:
            hf_info = _upload_to_hub(onnx_path, args.upload_hf_repo)

        manifest: dict[str, object] = {
            "model": onnx_path.name,
            "arch": arch,
            "encoder": encoder,
            "encoder_weights": encoder_weights_value(encoder, True),
            "input_size": size,
            "input_name": "input",
            "output_name": "logits",
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "classes": ["background", "healthy_leaf", "lesion"],
            "class_weights": list(
                loss_class_weights(str(checkpoint.get("loss") or getattr(args, "loss", "nd02")))
            ),
            "opset_version": OPSET_VERSION,
            "sha256": sha256_file(onnx_path),
            "size_bytes": onnx_path.stat().st_size,
            "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 4),
            "gate_b": gate_b,
            "gate_d": art["gate_d"],
            "bench_fp32": art["bench_fp32"],
            "int8": art["int8"],
            "pip_freeze": pip_freeze.name,
            "hf_upload": hf_info,
            "best_devval_lesion_dice": checkpoint.get("val_lesion_dice", checkpoint.get("best")),
            "checkpoint": {
                "file": ckpt_path.name,
                "role": ckpt_role,
                "epoch": checkpoint.get("ep"),
                "select_metric": checkpoint.get("select_metric"),
                "epoch_metrics": checkpoint.get("epoch_metrics"),
            },
            "selection": _load_selection(out_dir, checkpoint),
            "seed": seed,
            "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if is_dynamic or size != base_size:
            # Extra keys only for non-v1 exports so MODEL_MANIFEST.json keeps its layout.
            manifest.update(
                {
                    "trained_input_size": base_size,
                    "dynamic_hw": is_dynamic,
                    "input_shape": (
                        [1, 3, "height", "width"] if is_dynamic else [1, 3, size, size]
                    ),
                    "checked_input_sizes": [int(v) for v in check_sizes],
                    "bench_fp32_by_size": art["bench_by_size"],
                }
            )
        _write_json(out_dir / size_names["manifest"], manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        manifests.append(manifest)
        index_rows.append(
            {
                "model": onnx_path.name,
                "manifest": size_names["manifest"],
                "input_size": size,
                "dynamic_hw": is_dynamic,
                "sha256": manifest["sha256"],
                "gate_d_passed": bool(_as_dict(art["gate_d"]).get("passed")),
            }
        )

    if len(index_rows) > 1:
        suffix = "" if ckpt_role == "best" else f"_{ckpt_role}"
        _write_json(
            out_dir / f"EXPORT_INDEX{suffix}.json",
            {
                "checkpoint": ckpt_path.name,
                "trained_input_size": base_size,
                "exports": index_rows,
                "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
    return manifests[0]


def _as_path(value: object) -> Path:
    """Narrow an artifact dict value to ``Path``."""
    if not isinstance(value, Path):
        raise TypeError(f"expected Path, got {type(value).__name__}")
    return value


def _as_dict(value: object) -> dict[str, object]:
    """Narrow an artifact dict value to ``dict``."""
    if not isinstance(value, dict):
        raise TypeError(f"expected dict, got {type(value).__name__}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the Kaggle/Colab pipeline."""
    parser = argparse.ArgumentParser(
        description="LeafTrace Phase 4 3-class U-Net trainer (Kaggle/Colab T4)"
    )
    parser.add_argument("--data-root", default="data", help="Root containing mapping.csv folders")
    parser.add_argument("--out-dir", default="runs/phase4", help="Output directory")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="SUBSTR",
        help="Case-insensitive path substring to skip while discovering samples",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "gate_b", "train", "export", "all", "cost"),
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--backbone",
        choices=tuple(BACKBONE_PRESETS),
        default=DEFAULT_BACKBONE,
        help="Model preset (arch + encoder); default b1 = U-Net + MobileNetV3-Small",
    )
    parser.add_argument(
        "--arch",
        choices=tuple(ARCH_CLASSES),
        default=None,
        help="Override the preset's decoder architecture",
    )
    parser.add_argument(
        "--encoder",
        default=None,
        help="Override the preset's smp encoder name (e.g. tu-mobilenetv3_large_100)",
    )
    parser.add_argument(
        "--cost-backbones",
        default=",".join(BACKBONE_PRESETS),
        metavar="NAME[,NAME...]",
        help="--mode cost: presets to measure (default: all)",
    )
    parser.add_argument(
        "--cost-threads",
        default="1,4",
        metavar="N[,N...]",
        help="--mode cost: ORT intra-op thread counts to time (default 1,4)",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--loss",
        choices=LOSS_CHOICES,
        default="nd02",
        help=(
            "Training loss for full=1 samples (default nd02 = v1/B1; "
            "edge_small up-weights leaf margins and tiny lesion spots)"
        ),
    )
    parser.add_argument(
        "--aug-preset",
        choices=AUG_PRESETS,
        default=DEFAULT_AUG_PRESET,
        help=(
            "Training augmentation preset (default = D4 + 0.8~1.2 brightness; "
            "color_strong = wider brightness/contrast, HSV hue/sat shift, shadow ramp)"
        ),
    )
    parser.add_argument(
        "--real-repeat",
        type=int,
        default=1,
        help="Repeat each real-photo (ds16) training sample this many times per epoch",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=INPUT_SIZE,
        help=(
            "Square training/validation input size, a multiple of 32 (default 256). "
            "Stored as the checkpoint input_size, so export keeps it as the base size"
        ),
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    parser.add_argument(
        "--select-metric",
        choices=SELECT_METRICS,
        default=DEFAULT_SELECT_METRIC,
        help=(
            "best.pt selection: real_dice = ds16 devval lesion Dice with MCID tie-break "
            "and healthy FP gate (falls back to val_dice without ds16 devval); "
            "val_dice = v1 rule"
        ),
    )
    parser.add_argument(
        "--select-mcid",
        type=float,
        default=SELECT_MCID,
        help="real_dice differences below this are ties (default 0.02)",
    )
    parser.add_argument(
        "--select-max-healthy-fp",
        type=float,
        default=SELECT_MAX_HEALTHY_FP,
        help="Reject epochs whose devval healthy-leaf FP rate exceeds this (default 0.05)",
    )
    parser.add_argument(
        "--gate-b-steps",
        type=int,
        default=GATE_B_STEPS,
        help=f"Gate B optimizer steps (default {GATE_B_STEPS}; v1 used {GATE_B_STEPS_V1})",
    )
    parser.add_argument(
        "--export-ckpt",
        choices=tuple(CHECKPOINT_FILES),
        default="best",
        help="Checkpoint to export; non-best roles write *_<role> files",
    )
    parser.add_argument(
        "--export-sizes",
        default=None,
        metavar="N[,N...]",
        help=(
            "Comma-separated fixed ONNX input sizes, each a multiple of 32 "
            "(e.g. 256,384,512). Default: the checkpoint input_size (256). "
            "The training size keeps leaftrace_unet.onnx; others write "
            "leaftrace_unet_<N>.onnx + MODEL_MANIFEST_<N>.json"
        ),
    )
    parser.add_argument(
        "--export-dynamic-hw",
        action="store_true",
        help=(
            "Also export leaftrace_unet_dynhw.onnx with symbolic H/W axes, "
            "Gate D-checked at every --export-sizes value"
        ),
    )
    parser.add_argument("--quantize-int8", action="store_true", help="Also export INT8 model")
    parser.add_argument("--upload-hf-repo", default=None, help="HF Hub repo id (needs HF_TOKEN)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the requested stage(s)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    print("argv: " + " ".join(sys.argv if argv is None else ["<main>", *argv]), flush=True)
    try:
        validate_export_size(args.train_size)
    except (TypeError, ValueError) as exc:
        parser.error(f"--train-size: {exc}")
    if args.export_sizes is not None:
        # Fail before training starts instead of at the export stage.
        try:
            parse_export_sizes(args.export_sizes)
        except (TypeError, ValueError) as exc:
            parser.error(f"--export-sizes: {exc}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = ["smoke", "gate_b", "train", "export"] if args.mode == "all" else [args.mode]
    for stage in stages:
        print(f"=== stage: {stage} ===", flush=True)
        if stage == "smoke":
            run_smoke(args)
        elif stage == "gate_b":
            run_gate_b(args)
        elif stage == "train":
            run_train(args)
        elif stage == "cost":
            run_cost(args)
        else:
            run_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

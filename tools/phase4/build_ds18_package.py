"""Build the Phase 4 private training package (DS-16, DS-18, PlantVillage masks).

The builder reads only development-split manifests and user-supplied label
folders, writes a self-contained Kaggle/Colab package plus Gate A inspection
artifacts, and refuses any path that belongs to sealed evaluation data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from leaftrace.constants import SEED
from leaftrace.core.int_area import resize_area_int
from leaftrace.core.io import check_same_aspect, load_oriented_array
from leaftrace.core.letterbox import border_fill, letterbox_box, pad_to_box
from leaftrace.evalkit import load_manual_mask_012
from leaftrace.hashing import sha256_file
from leaftrace.paths import assert_safe_path as _assert_safe_path
from leaftrace.paths import data_root, work_root

SIZE = 256
HEALTHY_CLASS = "Tomato___healthy"
MIN_LEAF_AREA_RATIO = 0.05
MAX_LEAF_AREA_RATIO = 0.98
MIN_TRANSPLANT_PX = 16
DONOR_GREEN_MARGIN = 8.0
SPLITS = ("train", "devval")

# Colour profiles for synthetic lesions. "v1" reproduces the first package byte for
# byte (with halo_as_lesion=False). "b1_real_matched" moves lesion colour toward the
# DS-16 train manual labels: lighter, less red necrosis plus olive/straw faded margins.
COLOR_PROFILE_V1 = "v1"
COLOR_PROFILE_B1 = "b1_real_matched"
COLOR_PROFILES = (COLOR_PROFILE_V1, COLOR_PROFILE_B1)
DEFAULT_COLOR_PROFILE = COLOR_PROFILE_B1
DEFAULT_HALO_AS_LESION = True
FADED_MARGIN_PROB = 0.55
TRANSPLANT_HALO_PROB = 0.55
# Donor-to-target brightness gain limits for transplanted DS-16 lesions. Measured v1
# transplants were already brighter than the real labels (L* 43 vs 40), so B1 caps the
# brightening lower and allows a little more darkening.
TRANSPLANT_GAIN = {COLOR_PROFILE_V1: (0.80, 1.20), COLOR_PROFILE_B1: (0.75, 1.10)}

MANIFEST_COLUMNS = (
    "split",
    "image",
    "mask",
    "full",
    "source_type",
    "source_relpath",
    "source_leaf_id",
    "source_group_id",
    "source_sha256",
)

DEFAULT_SPLIT_CSV = work_root() / "phase1" / "split_v1_dev.csv"
DEFAULT_DS16_DIR = work_root() / "phase1" / "gimp_labeling" / "02_ds16_train_20"
DEFAULT_DS17_VAL_DIR = work_root() / "phase1" / "gimp_labeling" / "03_ds17_val_20"
DEFAULT_PV_ROOT = data_root() / "raw" / "ds01_plantvillage"
DEFAULT_OUT_DIR = work_root() / "phase4"

_FIELD_KEYS = {
    "relpath": "relpaths",
    "sha256": "sha256s",
    "seg_sha256": "seg_sha256s",
    "leaf_id": "leaf_ids",
    "group_id": "group_ids",
}


# ---------------------------------------------------------------------------
# Path guards and IO helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_safe_path(path)
    with path.open(newline="", encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def _load_rgb(root: Path, rel: str) -> np.ndarray:
    path = root / rel
    _assert_safe_path(path)
    return load_oriented_array(path, mode="RGB")


def _pad_to_square(arr: np.ndarray, fill: int | Sequence[int]) -> np.ndarray:
    """Centre a non-square array on a square canvas instead of stretching it.

    Same geometry as inference (``core.letterbox``). Padding keeps the leaf shape,
    so the lesion-to-leaf area ratio survives the later resize.
    """
    height, width = arr.shape[:2]
    return pad_to_box(arr, letterbox_box(height, width, SIZE, SIZE), fill)


def _border_fill(rgb: np.ndarray) -> tuple[int, ...]:
    """Backdrop estimate shared with inference: lower median of the border ring."""
    return border_fill(rgb)


def _fit_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return a 256x256 uint8 RGB array (integer area downscale, bilinear upscale).

    Non-square sources are padded to a square with the border colour first, matching
    ``SPEC-unet-preprocess.md`` and ``leaftrace.unet.preprocess_unet_rgb``.
    """
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.shape[:2] == (SIZE, SIZE):
        return arr
    arr = np.ascontiguousarray(_pad_to_square(arr, _border_fill(arr)))
    height, width = arr.shape[:2]
    if height >= SIZE and width >= SIZE:
        return resize_area_int(arr, SIZE, SIZE)
    return cv2.resize(arr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def _fit_mask(mask: np.ndarray) -> np.ndarray:
    """Return a 256x256 {0, 1, 2} mask; non-square masks are padded with background (0)."""
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.shape[:2] != (SIZE, SIZE):
        arr = _pad_to_square(arr, 0)
        arr = cv2.resize(arr, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    values = {int(v) for v in np.unique(arr)}
    if not values <= {0, 1, 2}:
        raise AssertionError(f"Mask values outside {{0, 1, 2}}: {sorted(values)}")
    return arr


def _require_package_size(arr: np.ndarray, what: str) -> None:
    """PlantVillage inputs are used at native 256x256; anything else is a data error."""
    if arr.shape[:2] != (SIZE, SIZE):
        height, width = arr.shape[:2]
        raise ValueError(f"ERR_PV_SIZE: {what} is {width}x{height}, expected {SIZE}x{SIZE}")


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(path, format="PNG")


def _write_png_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(np.ascontiguousarray(mask, dtype=np.uint8)).save(path, format="PNG")


def _leaf_mask_from_segmented(seg_rgb: np.ndarray) -> np.ndarray:
    return np.asarray(seg_rgb).max(axis=-1) > 10


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes so dark leaf crevices do not punch background into the leaf."""
    filled = np.asarray(mask, dtype=bool).copy()
    if not filled.any():
        return filled
    height, width = filled.shape
    background = (~filled).astype(np.uint8)
    padded = np.ones((height + 2, width + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = background
    flood_mask = np.zeros((height + 4, width + 4), dtype=np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 2)
    exterior = padded[1:-1, 1:-1] == 2
    holes = (background == 1) & ~exterior
    return filled | holes


def _blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    kernel = max(3, round(sigma * 4) | 1)
    return cv2.GaussianBlur(np.asarray(arr, dtype=np.float32), (kernel, kernel), sigma)


def _noise(nrng: np.random.Generator, sigma: float) -> np.ndarray:
    return nrng.normal(0.0, sigma, (SIZE, SIZE, 1)).astype(np.float32)


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Split manifest and blacklist
# ---------------------------------------------------------------------------


@dataclass
class Blacklist:
    """Row-level blacklist sets grouped by provenance source."""

    sources: dict[str, dict[str, set[str]]] = field(default_factory=dict)

    def add_rows(self, source: str, rows: Iterable[dict[str, str]]) -> None:
        index = self.sources.setdefault(
            source, {key: set() for key in _FIELD_KEYS.values()}
        )
        for row in rows:
            for field_name, key in _FIELD_KEYS.items():
                value = (row.get(field_name) or "").strip()
                if value:
                    index[key].add(value)

    @staticmethod
    def _row_value(row: dict[str, str], field_name: str) -> str:
        raw = row.get(field_name) or row.get(f"source_{field_name}")
        if not raw and field_name == "seg_sha256":
            raw = row.get("source_sha256")
        return (raw or "").strip()

    def hits(self, row: dict[str, str]) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for source, index in self.sources.items():
            fields = []
            for field_name, key in _FIELD_KEYS.items():
                value = self._row_value(row, field_name)
                if value and value in index[key]:
                    fields.append(field_name)
            if fields:
                found[source] = fields
        return found

    def overlap(self, rows: Sequence[dict[str, str]], source: str) -> dict[str, int]:
        index = self.sources.get(source, {key: set() for key in _FIELD_KEYS.values()})
        counts = {}
        for field_name, key in _FIELD_KEYS.items():
            values = {self._row_value(r, field_name) for r in rows}
            values.discard("")
            counts[key] = len(values & index[key])
        return counts

    def size(self, source: str) -> dict[str, int]:
        index = self.sources.get(source, {})
        return {key: len(index.get(key, ())) for key in _FIELD_KEYS.values()}


def _load_split_data(path: Path) -> tuple[list[dict[str, str]], dict[str, int]]:
    rows = _read_csv(path)
    if not rows:
        raise RuntimeError(f"Split manifest is empty: {path}")
    if any(r.get("split") == "test" for r in rows):
        raise AssertionError(f"{path} must never contain test split rows")
    counts = Counter((r.get("split") or "").strip() for r in rows)
    return rows, dict(counts)


def _ds17_blacklist_rows(val_dir: Path | None) -> tuple[bool, list[dict[str, str]]]:
    """Read only the DS-17 val mapping (never its images or masks)."""
    if val_dir is None:
        return False, []
    mapping = Path(val_dir) / "mapping.csv"
    _assert_safe_path(mapping)
    if not mapping.exists():
        return False, []
    return True, _read_csv(mapping)


# ---------------------------------------------------------------------------
# DS-16 manual labels
# ---------------------------------------------------------------------------


@dataclass
class Ds16Sample:
    index: str
    relpath: str
    leaf_id: str
    group_id: str
    sha256: str
    cls: str
    image: np.ndarray
    mask: np.ndarray


def _load_ds16(
    ds16_dir: Path,
    split_rows: Sequence[dict[str, str]],
    blacklist: Blacklist,
) -> list[Ds16Sample]:
    mapping_path = ds16_dir / "mapping.csv"
    rows = _read_csv(mapping_path)
    if not rows:
        raise RuntimeError(f"DS-16 mapping is empty: {mapping_path}")
    split_by_rel = {r["relpath"]: r for r in split_rows}
    samples: list[Ds16Sample] = []
    for row in rows:
        if (row.get("split") or "").strip() != "train":
            raise AssertionError(f"DS-16 row {row.get('index')} is not split=train")
        split_row = split_by_rel.get(row["relpath"])
        if split_row is None:
            raise AssertionError(f"DS-16 relpath missing from split manifest: {row['relpath']}")
        if split_row.get("split") != "train":
            raise AssertionError(
                f"DS-16 relpath {row['relpath']} is split={split_row.get('split')} upstream"
            )
        hits = blacklist.hits(row)
        if hits:
            raise AssertionError(f"DS-16 row {row['index']} overlaps blacklist {hits}")

        image_path = ds16_dir / "images" / row["work_image"]
        mask_path = ds16_dir / "masks" / row["expected_mask"]
        _assert_safe_path(image_path)
        _assert_safe_path(mask_path)
        # Compare the pair at source resolution, before either side is resized.
        image = _load_rgb(ds16_dir / "images", row["work_image"])
        mask = load_manual_mask_012(mask_path)
        check_same_aspect(image.shape, mask.shape, what=f"DS-16 {mask_path.name}")
        if mask.shape != image.shape[:2]:
            raise AssertionError(
                f"DS-16 mask {mask_path.name} shape {mask.shape} != image {image.shape[:2]}"
            )
        image = _fit_rgb(image)
        mask = _fit_mask(mask)
        values = {int(v) for v in np.unique(mask)}
        if not values <= {0, 1, 2}:
            raise AssertionError(f"DS-16 mask {mask_path.name} has values {sorted(values)}")
        if int((mask > 0).sum()) <= 0:
            raise AssertionError(f"DS-16 mask {mask_path.name} has no leaf pixels")
        samples.append(
            Ds16Sample(
                index=str(row["index"]),
                relpath=row["relpath"],
                leaf_id=row["leaf_id"],
                group_id=split_row["group_id"],
                sha256=row["sha256"],
                cls=row["class"],
                image=image,
                mask=mask,
            )
        )
    return samples


def _partition_ds16(
    samples: Sequence[Ds16Sample], rng: random.Random
) -> dict[str, str]:
    """Assign 3 of every 4 DS-16 images per class to train and 1 to devval."""
    by_class: dict[str, list[Ds16Sample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.cls].append(sample)
    side: dict[str, str] = {}
    for cls in sorted(by_class):
        group = sorted(by_class[cls], key=lambda s: s.index)
        rng.shuffle(group)
        n_dev = len(group) // 4
        if len(group) >= 2:
            n_dev = max(1, n_dev)
        for offset, sample in enumerate(group):
            side[sample.index] = "devval" if offset < n_dev else "train"
    return side


def _partition_groups(
    train_rows: Sequence[dict[str, str]],
    assigned: dict[str, str],
    rng: random.Random,
    devval_fraction: float = 0.15,
) -> dict[str, str]:
    """Split remaining training groups so no group spans train and devval."""
    groups = sorted({r["group_id"] for r in train_rows if r["group_id"] not in assigned})
    rng.shuffle(groups)
    n_dev = round(len(groups) * devval_fraction)
    if len(groups) >= 4:
        n_dev = max(1, n_dev)
    group_side = dict(assigned)
    for offset, group_id in enumerate(groups):
        group_side[group_id] = "devval" if offset < n_dev else "train"
    return group_side


# ---------------------------------------------------------------------------
# Generation helpers (all procedural, no external background imagery)
# ---------------------------------------------------------------------------


def _paper_background(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(185.0, 248.0)
    tint = np.array(
        [rng.uniform(-5, 5), rng.uniform(-4, 4), rng.uniform(-6, 6)], dtype=np.float32
    )
    bg = np.full((SIZE, SIZE, 3), base, dtype=np.float32) + tint
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    angle = rng.uniform(0.0, math.pi)
    ramp = (xx * math.cos(angle) + yy * math.sin(angle)).astype(np.float32)
    ramp = ramp / float(SIZE) - 0.5
    sign = 1.0 if rng.random() < 0.5 else -1.0
    bg += ramp[..., None] * rng.uniform(10.0, 45.0) * sign
    bg += _noise(nrng, rng.uniform(1.0, 3.5))
    return np.clip(bg, 0.0, 255.0)


def _cloth_background(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(45.0, 120.0)
    period = float(rng.choice((3, 4, 5, 6)))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    weave = np.sin(2 * math.pi * xx / period + rng.uniform(0, 6.28)) + np.sin(
        2 * math.pi * yy / period + rng.uniform(0, 6.28)
    )
    shade = base + weave.astype(np.float32) * rng.uniform(4.0, 14.0)
    rgb = np.stack(
        [shade, shade * rng.uniform(0.98, 1.02), shade * rng.uniform(0.90, 1.06)],
        axis=-1,
    ).astype(np.float32)
    rgb = _blur(rgb, rng.uniform(0.5, 1.2))
    rgb += _noise(nrng, rng.uniform(2.0, 5.0))
    return np.clip(rgb, 0.0, 255.0)


def _bokeh_background(rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    canvas = np.full((SIZE, SIZE, 3), rng.uniform(25.0, 70.0), dtype=np.float32)
    for _ in range(rng.randint(18, 34)):
        if rng.random() < 0.5:
            color = np.array(
                [rng.uniform(25, 80), rng.uniform(90, 190), rng.uniform(35, 95)],
                dtype=np.float32,
            )
        else:
            color = np.array(
                [rng.uniform(70, 150), rng.uniform(50, 110), rng.uniform(30, 70)],
                dtype=np.float32,
            )
        center = (rng.randrange(-40, SIZE + 40), rng.randrange(-40, SIZE + 40))
        axes = (rng.randint(10, 70), rng.randint(8, 50))
        blob = np.zeros((SIZE, SIZE), dtype=np.float32)
        cv2.ellipse(blob, center, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        blob = _blur(blob, 1.5)[..., None]
        alpha = rng.uniform(0.15, 0.60)
        canvas = canvas * (1 - alpha * blob) + color * alpha * blob
    canvas = _blur(canvas, rng.uniform(6.0, 14.0))
    canvas += _noise(nrng, rng.uniform(1.5, 4.0))
    return np.clip(canvas, 0.0, 255.0)


def _make_background(rng: random.Random, nrng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "paper":
        return _paper_background(rng, nrng)
    if kind == "cloth":
        return _cloth_background(rng, nrng)
    return _bokeh_background(rng, nrng)


def _composite_background(
    rgb: np.ndarray, leaf: np.ndarray, bg: np.ndarray
) -> np.ndarray:
    alpha = _blur(leaf.astype(np.float32), 0.9)[..., None]
    return rgb * alpha + bg * (1.0 - alpha)


def _cast_shadow(rng: random.Random, rgb: np.ndarray) -> np.ndarray:
    shadow = np.zeros((SIZE, SIZE), dtype=np.float32)
    if rng.random() < 0.6:
        center = (rng.randrange(0, SIZE), rng.randrange(-40, SIZE))
        axes = (rng.randint(40, 110), rng.randint(14, 46))
        cv2.ellipse(shadow, center, axes, rng.uniform(-25, 25), 0, 360, 1.0, -1)
    else:
        center = (rng.uniform(-60, SIZE + 60), rng.uniform(-60, SIZE + 60))
        box = cv2.boxPoints(
            ((center[0], center[1]), (rng.uniform(120, 320), rng.uniform(30, 90)), rng.uniform(-30, 30))
        )
        cv2.fillPoly(shadow, [box.astype(np.int32)], 1.0)
    shadow = _blur(shadow, rng.uniform(6.0, 16.0))
    shadow = np.clip(shadow * rng.uniform(0.8, 1.25), 0.0, 1.0)
    factor = 1.0 - shadow * rng.uniform(0.15, 0.40)
    return np.clip(rgb * factor[..., None], 0.0, 255.0)


def _add_distraction(rng: random.Random, rgb: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Paint a leaf-like fragment strictly in background pixels."""
    background = ~leaf
    clearance = cv2.distanceTransform(background.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(clearance >= 8.0)
    if len(ys) == 0:
        ys, xs = np.nonzero(background)
    if len(ys) == 0:
        return rgb
    out = np.asarray(rgb, dtype=np.float32)
    for _ in range(rng.randint(1, 2)):
        pick = rng.randrange(len(ys))
        center = (float(xs[pick]), float(ys[pick]))
        blob = _irregular_blob(rng, center, rng.uniform(7.0, 18.0))
        if not blob.any():
            continue
        tint = np.array(
            [rng.uniform(45, 110), rng.uniform(85, 170), rng.uniform(40, 100)],
            dtype=np.float32,
        )
        layer = np.empty((SIZE, SIZE, 3), dtype=np.float32)
        layer[...] = tint
        rim = blob & ~(cv2.erode(blob.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        layer[rim] = np.clip(layer[rim] * 0.72, 0.0, 255.0)
        alpha = _blur(blob.astype(np.float32), 2.0) * rng.uniform(0.45, 0.65)
        alpha *= 1.0 - _blur(leaf.astype(np.float32), 1.5)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        out = out * (1.0 - alpha) + layer * alpha
    return np.clip(out, 0.0, 255.0)


def _photometric_jitter(rng: random.Random, rgb: np.ndarray) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float32) / 255.0
    gain = rng.uniform(0.88, 1.12)
    white_balance = np.array(
        [
            1.0 + rng.uniform(-0.05, 0.05),
            1.0 + rng.uniform(-0.04, 0.04),
            1.0 + rng.uniform(-0.07, 0.07),
        ],
        dtype=np.float32,
    )
    out = np.clip(out * gain * white_balance, 0.0, 1.0) ** rng.uniform(0.92, 1.10)
    out8 = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.5:
        out8 = np.clip(_blur(out8, rng.uniform(0.4, 1.0)), 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.5:
        quality = int(rng.uniform(55, 90))
        bgr = cv2.cvtColor(out8, cv2.COLOR_RGB2BGR)
        ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded is not None:
                out8 = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return out8


def _irregular_blob(
    rng: random.Random, center: tuple[float, float], radius: float
) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dx = xx.astype(np.float32) - center[0]
    dy = yy.astype(np.float32) - center[1]
    dist = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    wobble = 1.0 + rng.uniform(0.12, 0.30) * np.sin(
        rng.uniform(2.0, 4.0) * theta + rng.uniform(0.0, 6.28)
    )
    return dist <= radius * wobble


def _fallback_lesion(rng: random.Random, leaf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(leaf)
    center = (float(xs.mean()), float(ys.mean()))
    lesion = _irregular_blob(rng, center, rng.uniform(5.0, 9.0)) & leaf
    ring = cv2.dilate(lesion.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    halo = ring & leaf & ~lesion
    return lesion, halo


def _procedural_lesions(
    rng: random.Random, leaf: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Draw spots, target rings, blights, or leaf-edge necrosis inside the leaf."""
    lesion_u8 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    halo_u8 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    inner = cv2.erode(leaf.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    ys, xs = np.nonzero(inner)
    if len(ys) == 0:
        return np.zeros_like(leaf, dtype=bool), np.zeros_like(leaf, dtype=bool)

    mode = rng.choices(("spots", "rings", "blight", "edge"), weights=(4, 2, 3, 2))[0]
    if mode == "spots":
        for _ in range(rng.randint(8, 48)):
            pick = rng.randrange(len(ys))
            center = (int(xs[pick]), int(ys[pick]))
            radius = max(1, round(rng.uniform(1.5, 5.0)))
            cv2.circle(lesion_u8, center, radius, 1, -1)
            if rng.random() < 0.60:
                cv2.circle(halo_u8, center, radius + 4, 1, -1)
    elif mode == "rings":
        for _ in range(rng.randint(1, 4)):
            pick = rng.randrange(len(ys))
            center = (int(xs[pick]), int(ys[pick]))
            core_r = max(2, round(rng.uniform(3.0, 8.0)))
            outer_r = core_r + rng.randint(3, 5)
            cv2.circle(lesion_u8, center, outer_r, 1, -1)
            cv2.circle(lesion_u8, center, core_r + 1, 0, -1)
            cv2.circle(lesion_u8, center, core_r, 1, -1)
            cv2.circle(halo_u8, center, outer_r + 4, 1, -1)
    elif mode == "blight":
        for _ in range(rng.randint(1, 3)):
            pick = rng.randrange(len(ys))
            center = (float(xs[pick]), float(ys[pick]))
            blob = _irregular_blob(rng, center, rng.uniform(12.0, 34.0))
            lesion_u8[blob & inner] = 1
            ring = cv2.dilate(blob.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            halo_u8[ring & inner & ~blob] = 1
    else:
        eroded = cv2.erode(leaf.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        boundary = np.nonzero(leaf & ~eroded)
        if len(boundary[0]) == 0:
            return _fallback_lesion(rng, leaf)
        pick = rng.randrange(len(boundary[0]))
        center = (float(boundary[1][pick]), float(boundary[0][pick]))
        blob = _irregular_blob(rng, center, rng.uniform(14.0, 38.0))
        lesion_u8[blob & leaf] = 1
        ring = cv2.dilate(blob.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        halo_u8[ring & leaf & ~blob] = 1

    lesion = lesion_u8 > 0
    lesion = lesion & leaf if mode == "edge" else lesion & inner
    halo = halo_u8 > 0
    halo &= leaf & ~lesion
    return lesion, halo


def _check_profile(profile: str) -> None:
    if profile not in COLOR_PROFILES:
        raise ValueError(f"Unknown colour profile {profile!r}; expected one of {COLOR_PROFILES}")


def _necrotic_color(
    rng: random.Random, profile: str = DEFAULT_COLOR_PROFILE
) -> np.ndarray:
    """Sample a realistic necrotic tone; always R >= G >= B so necrosis never turns green."""
    _check_profile(profile)
    if profile == COLOR_PROFILE_B1:
        return _necrotic_color_b1(rng)
    palette = rng.choices(
        ("dark_brown", "tan_necrosis", "charcoal"), weights=(5, 3, 2)
    )[0]
    if palette == "dark_brown":
        red = rng.uniform(54.0, 118.0)
        green = red * rng.uniform(0.60, 0.80)
        blue = green * rng.uniform(0.45, 0.72)
    elif palette == "tan_necrosis":
        red = rng.uniform(112.0, 165.0)
        green = red * rng.uniform(0.72, 0.86)
        blue = green * rng.uniform(0.48, 0.70)
    else:
        red = rng.uniform(28.0, 56.0)
        green = red * rng.uniform(0.80, 0.94)
        blue = green * rng.uniform(0.72, 0.90)
    return np.array([red, green, blue], dtype=np.float32)


def _necrotic_color_b1(rng: random.Random) -> np.ndarray:
    """B1 necrotic core: a wide spread from charcoal to tan/straw with olive browns between.

    The spread mirrors the wide L* range of the DS-16 train labels (pixel L* std ~19).
    The ratios keep R >= G >= B, so the core is never green; only the faded margin and
    the chlorotic halo blend may end up with a slightly negative a*.
    """
    palette = rng.choices(
        ("olive_brown", "tan_straw", "dark_brown", "charcoal"), weights=(3, 7, 3, 6)
    )[0]
    if palette == "olive_brown":
        red = rng.uniform(70.0, 125.0)
        green = red * rng.uniform(0.82, 0.96)
        blue = green * rng.uniform(0.48, 0.72)
    elif palette == "tan_straw":
        red = rng.uniform(125.0, 180.0)
        green = red * rng.uniform(0.84, 0.97)
        blue = green * rng.uniform(0.50, 0.72)
    elif palette == "dark_brown":
        red = rng.uniform(48.0, 96.0)
        green = red * rng.uniform(0.68, 0.84)
        blue = green * rng.uniform(0.48, 0.74)
    else:
        red = rng.uniform(22.0, 48.0)
        green = red * rng.uniform(0.84, 0.97)
        blue = green * rng.uniform(0.74, 0.92)
    return np.array([red, green, blue], dtype=np.float32)


def _faded_margin_color(rng: random.Random) -> np.ndarray:
    """Olive/straw tone for the faded outer part of a lesion (yellow-green, never leaf green)."""
    red = rng.uniform(88.0, 135.0)
    green = red * rng.uniform(0.94, 1.05)
    blue = green * rng.uniform(0.45, 0.68)
    return np.array([red, green, blue], dtype=np.float32)


def _chlorotic_halo_color(rng: random.Random) -> np.ndarray:
    """B1 halo tint: muted olive-yellow (R >= G) that reads yellow-green over a green leaf.

    Darker and warmer than the bright v1 halo, so labelled halo pixels land near the
    olive-green part of the real labels (ADR-006 section 5-2: L* ~42, a* ~-9 to -5).
    """
    red = rng.uniform(86.0, 128.0)
    green = red * rng.uniform(0.81, 0.90)
    blue = green * rng.uniform(0.45, 0.62)
    return np.array([red, green, blue], dtype=np.float32)


def _lesion_rim(lesion: np.ndarray) -> np.ndarray:
    rim = cv2.dilate(lesion.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return rim & ~lesion


def _paint_halo_b1(
    rng: random.Random,
    nrng: np.random.Generator,
    rgb: np.ndarray,
    lesion: np.ndarray,
    halo: np.ndarray,
) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float32)
    if not halo.any():
        return out
    # Low-frequency mottling: real chlorotic margins range from dull olive to dark brown.
    mottle = _blur(nrng.normal(0.0, 1.0, (SIZE, SIZE)).astype(np.float32), 2.0)
    mottle = mottle / max(float(mottle.std()), 1e-6)
    gain = np.clip(1.0 + rng.uniform(0.20, 0.32) * mottle, 0.45, 1.60)[..., None]
    color = _chlorotic_halo_color(rng)[None, None, :] * gain
    # Nearly uniform inside the labelled halo so labelled pixels are visibly chlorotic.
    halo_alpha = np.clip(_blur(halo.astype(np.float32), 1.0) * 1.5, 0.0, 1.0)
    halo_alpha = halo_alpha * rng.uniform(0.60, 0.85)
    halo_alpha = halo_alpha * (1.0 - _blur(lesion.astype(np.float32), 0.8))
    alpha = halo_alpha[..., None]
    return out * (1.0 - alpha) + color * alpha


def _paint_lesions_b1(
    rng: random.Random,
    nrng: np.random.Generator,
    rgb: np.ndarray,
    lesion: np.ndarray,
    halo: np.ndarray,
) -> np.ndarray:
    out = _paint_halo_b1(rng, nrng, rgb, lesion, halo)
    if not lesion.any():
        return np.clip(out, 0.0, 255.0)
    core = _necrotic_color_b1(rng)
    alpha = np.clip(_blur(lesion.astype(np.float32), 0.8) * 1.8, 0.0, 1.0)[..., None]
    texture = 1.0 + _noise(nrng, 0.12)
    base = np.broadcast_to(core[None, None, :], (SIZE, SIZE, 3)).astype(np.float32)
    if rng.random() < FADED_MARGIN_PROB:
        # Dark centre fading to an olive/straw margin, as in the manual DS-16 labels.
        fade = _faded_margin_color(rng)
        dist = cv2.distanceTransform(lesion.astype(np.uint8), cv2.DIST_L2, 3)
        width = rng.uniform(1.5, 4.5)
        weight = np.clip(dist / width, 0.0, 1.0)[..., None]
        base = core[None, None, :] * weight + fade[None, None, :] * (1.0 - weight)
    layer = np.clip(base * texture, 0.0, 255.0)
    flecks = (nrng.random((SIZE, SIZE)) < 0.18) & lesion
    layer[flecks] = np.clip(layer[flecks] + np.array([30, 22, 14], np.float32), 0.0, 255.0)
    out = out * (1.0 - alpha) + layer * alpha
    rim = _lesion_rim(lesion)
    if rim.any():
        out[rim] = 0.7 * out[rim] + 0.3 * np.array([92, 72, 44], dtype=np.float32)
    return np.clip(out, 0.0, 255.0)


def _paint_lesions(
    rng: random.Random,
    nrng: np.random.Generator,
    rgb: np.ndarray,
    lesion: np.ndarray,
    halo: np.ndarray,
    profile: str = DEFAULT_COLOR_PROFILE,
) -> np.ndarray:
    _check_profile(profile)
    if profile == COLOR_PROFILE_B1:
        return _paint_lesions_b1(rng, nrng, rgb, lesion, halo)
    out = np.asarray(rgb, dtype=np.float32)
    if halo.any():
        halo_color = np.array(
            [rng.uniform(150, 200), rng.uniform(190, 222), rng.uniform(45, 85)],
            dtype=np.float32,
        )
        halo_alpha = _blur(halo.astype(np.float32), 1.8) * rng.uniform(0.40, 0.65)
        halo_alpha = halo_alpha * (1.0 - _blur(lesion.astype(np.float32), 0.8))
        alpha = halo_alpha[..., None]
        out = out * (1.0 - alpha) + halo_color * alpha
    if lesion.any():
        core = _necrotic_color(rng, COLOR_PROFILE_V1)
        # Saturate the interior so the necrotic RGB ratio survives the soft 1-2 px edge.
        alpha = np.clip(_blur(lesion.astype(np.float32), 0.8) * 1.8, 0.0, 1.0)[..., None]
        texture = 1.0 + _noise(nrng, 0.12)
        layer = np.clip(core[None, None, :] * texture, 0.0, 255.0)
        flecks = (nrng.random((SIZE, SIZE)) < 0.18) & lesion
        layer[flecks] = np.clip(layer[flecks] + np.array([30, 22, 14], np.float32), 0.0, 255.0)
        out = out * (1.0 - alpha) + layer * alpha
        rim = cv2.dilate(lesion.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rim &= ~lesion
        if rim.any():
            out[rim] = 0.6 * out[rim] + 0.4 * np.array([70, 45, 35], dtype=np.float32)
    return np.clip(out, 0.0, 255.0)


@dataclass(frozen=True)
class LesionPatch:
    rgb: np.ndarray
    alpha: np.ndarray
    donor_luma: float


def _collect_lesion_patches(samples: Sequence[Ds16Sample]) -> list[LesionPatch]:
    patches: list[LesionPatch] = []
    for sample in samples:
        lesion = sample.mask == 2
        if not lesion.any():
            continue
        healthy = sample.mask == 1
        donor_luma = float(sample.image[healthy].mean()) if healthy.any() else 110.0
        count, labels = cv2.connectedComponents(lesion.astype(np.uint8), connectivity=8)
        for comp_id in range(1, count):
            comp = labels == comp_id
            area = int(comp.sum())
            if area < 24:
                continue
            ys, xs = np.nonzero(comp)
            box_h = int(ys.max() - ys.min()) + 1
            box_w = int(xs.max() - xs.min()) + 1
            if max(box_h, box_w) / float(max(1, min(box_h, box_w))) > 3.0:
                continue
            if area / float(box_h * box_w) < 0.35:
                continue
            y0 = max(0, int(ys.min()) - 3)
            y1 = min(SIZE, int(ys.max()) + 4)
            x0 = max(0, int(xs.min()) - 3)
            x1 = min(SIZE, int(xs.max()) + 4)
            # Coarse manual regions sometimes enclose green tissue; pasting those reads as a
            # painted-on green smudge and teaches "green = lesion", so keep only necrotic donors.
            core_rgb = sample.image[y0:y1, x0:x1][comp[y0:y1, x0:x1]]
            if core_rgb.size == 0:
                continue
            core_mean = core_rgb.mean(axis=0)
            if float(core_mean[1]) >= float(core_mean[0]) + DONOR_GREEN_MARGIN:
                continue
            rgb = sample.image[y0:y1, x0:x1].astype(np.float32)
            core = comp[y0:y1, x0:x1].astype(np.float32)
            alpha = _blur(core, 1.1) * _blur(core, 0.35)
            patches.append(LesionPatch(rgb=rgb, alpha=alpha, donor_luma=donor_luma))
    return patches


def _transplant_lesion(
    rng: random.Random,
    rgb: np.ndarray,
    leaf: np.ndarray,
    patches: Sequence[LesionPatch],
    profile: str = DEFAULT_COLOR_PROFILE,
) -> tuple[np.ndarray, np.ndarray]:
    _check_profile(profile)
    gain_lo, gain_hi = TRANSPLANT_GAIN[profile]
    empty = np.zeros_like(leaf, dtype=bool)
    if not patches:
        return rgb, empty
    inner = cv2.erode(leaf.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    ys, xs = np.nonzero(inner)
    if len(ys) == 0 or not leaf.any():
        return rgb, empty
    target_luma = float(rgb[leaf].mean())

    for _ in range(8):
        patch = patches[rng.randrange(len(patches))]
        patch_rgb, patch_alpha = patch.rgb, patch.alpha
        scale = rng.uniform(0.70, 1.30)
        height = max(3, round(patch_rgb.shape[0] * scale))
        width = max(3, round(patch_rgb.shape[1] * scale))
        if height > SIZE or width > SIZE:
            continue
        if rng.random() < 0.5:
            patch_rgb = patch_rgb[:, ::-1]
            patch_alpha = patch_alpha[:, ::-1]
        scaled_rgb = cv2.resize(patch_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        scaled_alpha = cv2.resize(
            patch_alpha, (width, height), interpolation=cv2.INTER_LINEAR
        )
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), rng.uniform(-75, 75), 1.0)
        scaled_rgb = cv2.warpAffine(
            scaled_rgb, matrix, (width, height), flags=cv2.INTER_LINEAR
        )
        scaled_alpha = cv2.warpAffine(
            scaled_alpha, matrix, (width, height), flags=cv2.INTER_LINEAR
        )

        pick = rng.randrange(len(ys))
        x0 = int(xs[pick]) - width // 2
        y0 = int(ys[pick]) - height // 2
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        copy_w = min(width - sx0, SIZE - dx0)
        copy_h = min(height - sy0, SIZE - dy0)
        if copy_w <= 0 or copy_h <= 0:
            continue

        placed = np.zeros_like(rgb)
        alpha_map = np.zeros((SIZE, SIZE), dtype=np.float32)
        placed[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = scaled_rgb[
            sy0 : sy0 + copy_h, sx0 : sx0 + copy_w
        ]
        alpha_map[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = scaled_alpha[
            sy0 : sy0 + copy_h, sx0 : sx0 + copy_w
        ]
        lesion = (alpha_map > 0.45) & leaf
        if int(lesion.sum()) < MIN_TRANSPLANT_PX:
            continue

        alpha_map = np.clip(alpha_map, 0.0, 1.0)
        gain = float(np.clip(target_luma / max(patch.donor_luma, 1.0), gain_lo, gain_hi))
        placed = np.clip(placed * gain, 0.0, 255.0)
        strength = alpha_map * rng.uniform(0.90, 1.0)
        out = rgb * (1.0 - strength[..., None]) + placed * strength[..., None]
        return np.clip(out, 0.0, 255.0), lesion

    return rgb, empty


@dataclass
class Synthesized:
    image: np.ndarray
    mask: np.ndarray
    stats: dict[str, object]


def synthesize_sample(
    rng: random.Random,
    nrng: np.random.Generator,
    base_rgb: np.ndarray,
    leaf: np.ndarray,
    *,
    diseased: bool,
    patches: Sequence[LesionPatch] = (),
    halo_as_lesion: bool = DEFAULT_HALO_AS_LESION,
    color_profile: str = DEFAULT_COLOR_PROFILE,
) -> Synthesized:
    """Compose one DS-18 sample with procedural domain variation.

    With ``halo_as_lesion`` the painted chlorotic halo (and the 1 px darkened rim) is
    labelled as lesion (class 2) instead of healthy leaf, always clipped to the leaf.
    """
    _check_profile(color_profile)
    b1 = color_profile == COLOR_PROFILE_B1
    rgb = np.asarray(base_rgb, dtype=np.float32)
    stats: dict[str, object] = {
        "background": None,
        "shadow": False,
        "fragment": False,
        "jitter": False,
        "transplant": False,
        "procedural": False,
        "halo_px": 0,
        "halo_labelled_px": 0,
    }
    if rng.random() < 0.55:
        kind = rng.choices(("paper", "cloth", "bokeh"), weights=(4, 3, 3))[0]
        stats["background"] = kind
        rgb = _composite_background(rgb, leaf, _make_background(rng, nrng, kind))
    if rng.random() < 0.15:
        rgb = _add_distraction(rng, rgb, leaf)
        stats["fragment"] = True

    lesion = np.zeros_like(leaf, dtype=bool)
    halo = np.zeros_like(leaf, dtype=bool)
    rim = np.zeros_like(leaf, dtype=bool)
    if diseased:
        if patches and rng.random() < 0.45:
            rgb, lesion = _transplant_lesion(rng, rgb, leaf, patches, color_profile)
            if int(lesion.sum()) >= MIN_TRANSPLANT_PX:
                stats["transplant"] = True
                if b1 and rng.random() < TRANSPLANT_HALO_PROB:
                    size = rng.choice((5, 7, 9))
                    ring = cv2.dilate(lesion.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
                    halo = ring & leaf & ~lesion
                    rgb = _paint_halo_b1(rng, nrng, rgb, lesion, halo)
        if int(lesion.sum()) < MIN_TRANSPLANT_PX:
            lesion = np.zeros_like(leaf, dtype=bool)
            halo = np.zeros_like(leaf, dtype=bool)
            for _ in range(6):
                lesion, halo = _procedural_lesions(rng, leaf)
                if int(lesion.sum()) >= 12:
                    break
            lesion = lesion & leaf
            halo = halo & leaf & ~lesion
            if not lesion.any():
                lesion, halo = _fallback_lesion(rng, leaf)
            rgb = _paint_lesions(rng, nrng, rgb, lesion, halo, color_profile)
            stats["procedural"] = True
            rim = _lesion_rim(lesion) & leaf
        halo = halo & leaf & ~lesion
        stats["halo_px"] = int(halo.sum())
        if halo_as_lesion:
            extra = (halo | rim) & leaf & ~lesion
            stats["halo_labelled_px"] = int(extra.sum())
            lesion = lesion | extra

    if rng.random() < 0.45:
        rgb = _cast_shadow(rng, rgb)
        stats["shadow"] = True
    if rng.random() < 0.40:
        rgb = _photometric_jitter(rng, rgb)
        stats["jitter"] = True

    lesion = lesion & leaf
    image = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
    mask = np.where(lesion, 2, np.where(leaf, 1, 0)).astype(np.uint8)
    if not ({int(v) for v in np.unique(mask)} <= {0, 1, 2}):
        raise AssertionError("Synthesized mask escaped the {0, 1, 2} label space")
    stats["lesion_px"] = int(lesion.sum())
    return Synthesized(image=image, mask=mask, stats=stats)


# ---------------------------------------------------------------------------
# Package assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildConfig:
    split_csv: Path = DEFAULT_SPLIT_CSV
    ds16_dir: Path = DEFAULT_DS16_DIR
    extra_real_dirs: tuple[Path, ...] = ()
    ds17_val_dir: Path | None = DEFAULT_DS17_VAL_DIR
    pv_root: Path = DEFAULT_PV_ROOT
    out_dir: Path = DEFAULT_OUT_DIR
    ds18_count: int = 1600
    seg_train_count: int = 1200
    seg_devval_count: int = 150
    seed: int = SEED
    halo_as_lesion: bool = DEFAULT_HALO_AS_LESION
    color_profile: str = DEFAULT_COLOR_PROFILE


def synthesis_policy(cfg: BuildConfig) -> dict[str, object]:
    """Describe the synthetic-lesion label and colour policy recorded with every build."""
    b1 = cfg.color_profile == COLOR_PROFILE_B1
    return {
        "policy_id": "b1" if (cfg.halo_as_lesion and b1) else (
            "v1" if not cfg.halo_as_lesion and not b1 else "mixed"
        ),
        "halo_as_lesion": bool(cfg.halo_as_lesion),
        "halo_label": "lesion(2), leaf-clipped" if cfg.halo_as_lesion else "healthy_leaf(1)",
        "rim_label": "lesion(2), leaf-clipped" if cfg.halo_as_lesion else "healthy_leaf(1)",
        "color_profile": cfg.color_profile,
        "transplant_gain_clip": list(TRANSPLANT_GAIN[cfg.color_profile]),
        "transplant_halo_prob": TRANSPLANT_HALO_PROB if b1 else 0.0,
        "faded_margin_prob": FADED_MARGIN_PROB if b1 else 0.0,
        "healthy_share_target": 0.20,
        "reference": (
            "DS-16 split=train manual labels only (ADR-006 section 5-3); "
            "DS-17 val images/masks and test are never read"
        ),
    }


@dataclass(frozen=True)
class HealthyLeaf:
    relpath: str
    leaf_id: str
    group_id: str
    sha256: str
    leaf_mask: np.ndarray


class _ImageCache:
    """Small FIFO cache so repeated base leaves do not re-decode every time."""

    def __init__(self, root: Path, limit: int = 192) -> None:
        self._root = root
        self._limit = max(1, limit)
        self._store: dict[str, np.ndarray] = {}
        self._order: list[str] = []

    def get(self, relpath: str) -> np.ndarray:
        cached = self._store.get(relpath)
        if cached is not None:
            return cached
        rgb = _load_rgb(self._root, relpath)
        _require_package_size(rgb, relpath)
        if len(self._order) >= self._limit:
            self._store.pop(self._order.pop(0), None)
        self._store[relpath] = rgb
        self._order.append(relpath)
        return rgb


@dataclass
class PackageSample:
    sample_id: str
    split: str
    full: str
    source_type: str
    relpath: str
    leaf_id: str
    group_id: str
    sha256: str
    image: np.ndarray
    mask: np.ndarray


def _emit(package_dir: Path, sample: PackageSample) -> dict[str, str]:
    image_rel = f"images/{sample.sample_id}.png"
    mask_rel = f"masks/{sample.sample_id}.png"
    _write_png_rgb(package_dir / image_rel, sample.image)
    _write_png_mask(package_dir / mask_rel, sample.mask)
    return {
        "split": sample.split,
        "image": image_rel,
        "mask": mask_rel,
        "full": sample.full,
        "source_type": sample.source_type,
        "source_relpath": sample.relpath,
        "source_leaf_id": sample.leaf_id,
        "source_group_id": sample.group_id,
        "source_sha256": sample.sha256,
    }


def _class_balanced_quotas(
    by_class: dict[str, Sequence[dict[str, str]]], total: int
) -> dict[str, int]:
    classes = sorted(by_class)
    if total <= 0 or not classes:
        return {cls: 0 for cls in classes}
    base, extra = divmod(total, len(classes))
    return {cls: base + (1 if offset < extra else 0) for offset, cls in enumerate(classes)}


def _sample_segmented_split(
    rng: random.Random,
    rows: Sequence[dict[str, str]],
    total: int,
    pv_root: Path,
) -> tuple[list[tuple[dict[str, str], np.ndarray, np.ndarray]], int]:
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_class[row["class"]].append(row)
    quotas = _class_balanced_quotas(dict(by_class), total)
    accepted: list[tuple[dict[str, str], np.ndarray, np.ndarray]] = []
    rejected = 0
    for cls in sorted(by_class):
        quota = quotas.get(cls, 0)
        if quota <= 0:
            continue
        ordered = sorted(by_class[cls], key=lambda r: r["relpath"])
        rng.shuffle(ordered)
        got = 0
        for row in ordered:
            if got >= quota:
                break
            seg = _load_rgb(pv_root / "segmented", row["seg_relpath"])
            _require_package_size(seg, row["seg_relpath"])
            leaf = _leaf_mask_from_segmented(seg)
            ratio = float(leaf.mean())
            if ratio < MIN_LEAF_AREA_RATIO or ratio > MAX_LEAF_AREA_RATIO:
                rejected += 1
                continue
            rgb = _load_rgb(pv_root / "color", row["relpath"])
            _require_package_size(rgb, row["relpath"])
            accepted.append((row, rgb, leaf))
            got += 1
    return accepted, rejected


def _write_manifest(package_dir: Path, rows: Sequence[dict[str, str]]) -> Path:
    path = package_dir / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in MANIFEST_COLUMNS})
    return path


def _write_zip(package_dir: Path, zip_path: Path) -> None:
    files = sorted(p for p in package_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in files:
            arcname = path.relative_to(package_dir).as_posix()
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, path.read_bytes())


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(rgb, dtype=np.float32)
    leaf = mask > 0
    lesion = mask == 2
    if lesion.any():
        out[lesion] = 0.4 * out[lesion] + 0.6 * np.array([230.0, 60.0, 45.0], np.float32)
    if leaf.any():
        eroded = cv2.erode(leaf.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        edge = leaf & ~eroded
        out[edge] = np.array([40.0, 240.0, 110.0], np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _caption_canvas(caption: str, width: int, height: int) -> np.ndarray:
    strip = np.full((height, width, 3), 22, dtype=np.uint8)
    cv2.putText(
        strip,
        caption,
        (6, height - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return strip


def _contact_sheet(
    entries: Sequence[tuple[Path, Path, str]], out_path: Path, columns: int = 5, rows: int = 4
) -> None:
    cell_h = SIZE + 22
    canvas = np.full((rows * cell_h, columns * SIZE, 3), 18, dtype=np.uint8)
    for index, (image_path, mask_path, caption) in enumerate(entries[: columns * rows]):
        with Image.open(image_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        tile = _overlay_mask(rgb, mask)
        row, col = divmod(index, columns)
        y0 = row * cell_h
        x0 = col * SIZE
        canvas[y0 : y0 + SIZE, x0 : x0 + SIZE] = tile
        canvas[y0 + SIZE : y0 + cell_h, x0 : x0 + SIZE] = _caption_canvas(
            caption, SIZE, 22
        )
    _write_png_rgb(out_path, canvas)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _verify_package(
    package_dir: Path, manifest_rows: Sequence[dict[str, str]]
) -> dict[str, object]:
    integrity: dict[str, object] = {
        "n_images": 0,
        "n_masks": 0,
        "all_images_256_rgb": True,
        "all_masks_256": True,
        "all_masks_values_012": True,
        "pv_masks_binary": True,
        "missing_files": 0,
        "lesion_outside_leaf": 0,
    }
    with (package_dir / "manifest.csv").open(encoding="utf-8", newline="") as fp:
        header = tuple(next(csv.reader(fp), ()))
    integrity["manifest_columns_ok"] = header == MANIFEST_COLUMNS
    n_images = 0
    n_masks = 0
    missing = 0
    for row in manifest_rows:
        image_path = package_dir / row["image"]
        mask_path = package_dir / row["mask"]
        if not image_path.exists() or not mask_path.exists():
            missing += 1
            continue
        with Image.open(image_path) as img:
            if img.size != (SIZE, SIZE) or img.mode != "RGB":
                integrity["all_images_256_rgb"] = False
        with Image.open(mask_path) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        n_images += 1
        n_masks += 1
        if mask.shape != (SIZE, SIZE):
            integrity["all_masks_256"] = False
        values = {int(v) for v in np.unique(mask)}
        if not values <= {0, 1, 2}:
            integrity["all_masks_values_012"] = False
        if row["source_type"] == "pv_seg_partial" and not values <= {0, 1}:
            integrity["pv_masks_binary"] = False
    integrity["n_images"] = n_images
    integrity["n_masks"] = n_masks
    integrity["missing_files"] = missing
    return integrity


def _manifest_counts(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    by_split = Counter(row["split"] for row in rows)
    by_type = Counter(row["source_type"] for row in rows)
    pair: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        pair[row["split"]][row["source_type"]] += 1
    return {
        "total": len(rows),
        "by_split": {split: by_split.get(split, 0) for split in SPLITS},
        "by_source_type": dict(sorted(by_type.items())),
        "by_split_source_type": {
            split: dict(sorted(counts.items())) for split, counts in sorted(pair.items())
        },
    }


def _train_devval_disjoint(rows: Sequence[dict[str, str]]) -> dict[str, int]:
    def collect(split: str, key: str) -> set[str]:
        return {row[key] for row in rows if row["split"] == split and row[key]}

    overlap = {}
    for key in ("source_group_id", "source_leaf_id", "source_sha256", "source_relpath"):
        overlap[key.replace("source_", "")] = len(
            collect("train", key) & collect("devval", key)
        )
    return overlap


# ---------------------------------------------------------------------------
# Build orchestration
# ---------------------------------------------------------------------------


def _check_extra_real_dir_safe(path: Path) -> None:
    """Reject sealed or DS-17 validation paths as extra real training label dirs."""
    _assert_safe_path(path)
    norm = str(path).replace("\\", "/").lower()
    abs_norm = str(path.resolve()).replace("\\", "/").lower()
    if "ds17" in norm or "ds17" in abs_norm:
        raise PermissionError(f"DS-17 paths cannot be used as extra real train labels: {path}")


def build_package(cfg: BuildConfig) -> dict[str, object]:
    """Create the DS-16/DS-18/PV package plus Gate A artifacts and return a report."""
    for path in (cfg.split_csv, cfg.ds16_dir, cfg.pv_root, cfg.out_dir):
        _assert_safe_path(path)
    for extra_dir in cfg.extra_real_dirs:
        _check_extra_real_dir_safe(extra_dir)
    if cfg.ds18_count < 2:
        raise ValueError("ds18_count must be at least 2 to populate both splits")
    _check_profile(cfg.color_profile)

    rng = random.Random(cfg.seed)
    nrng = np.random.default_rng(cfg.seed)
    split_rows, split_counts = _load_split_data(cfg.split_csv)

    blacklist = Blacklist()
    blacklist.add_rows("val", [r for r in split_rows if r["split"] == "val"])
    blacklist.add_rows(
        "excluded_near_dup", [r for r in split_rows if r["split"] == "excluded_near_dup"]
    )
    ds17_present, ds17_rows = _ds17_blacklist_rows(cfg.ds17_val_dir)
    blacklist.add_rows("ds17_val20", ds17_rows)

    ds16 = _load_ds16(cfg.ds16_dir, split_rows, blacklist)
    ds16_side = _partition_ds16(ds16, rng)

    # Extra manual real-photo label folders go into train ONLY, keeping the base
    # ds16 devval partition frozen for apples-to-apples comparisons.
    base_shas = {s.sha256 for s in ds16}
    base_rels = {s.relpath for s in ds16}
    devval_groups = {s.group_id for s in ds16 if ds16_side[s.index] == "devval"}
    extra_real: list[tuple[int, Ds16Sample]] = []
    seen_extra_shas: set[str] = set()
    seen_extra_rels: set[str] = set()
    for dir_idx, extra_dir in enumerate(cfg.extra_real_dirs, start=1):
        loaded = _load_ds16(extra_dir, split_rows, blacklist)
        for sample in sorted(loaded, key=lambda s: s.index):
            if sample.sha256 in base_shas or sample.relpath in base_rels:
                raise AssertionError(
                    f"Extra real sample {sample.relpath} duplicates base DS-16"
                )
            if sample.sha256 in seen_extra_shas or sample.relpath in seen_extra_rels:
                raise AssertionError(
                    f"Extra real sample {sample.relpath} duplicated across extra_real_dirs"
                )
            if sample.group_id in devval_groups:
                raise AssertionError(
                    f"Extra real sample {sample.relpath} shares devval group {sample.group_id}"
                )
            seen_extra_shas.add(sample.sha256)
            seen_extra_rels.add(sample.relpath)
            extra_real.append((dir_idx, sample))

    train_rows = [r for r in split_rows if r["split"] == "train"]
    assigned: dict[str, str] = {}
    for sample in ds16:
        assigned[sample.group_id] = ds16_side[sample.index]
    for _, sample in extra_real:
        assigned[sample.group_id] = "train"
    group_side = _partition_groups(train_rows, assigned, rng)

    def side_of(row: dict[str, str]) -> str:
        return group_side[row["group_id"]]

    package_dir = cfg.out_dir / "package" / "leaftrace-train"
    gate_dir = cfg.out_dir / "gate_a"
    zip_path = cfg.out_dir / "package" / "leaftrace-train.zip"
    _reset_dir(package_dir)
    _reset_dir(gate_dir)
    (package_dir / "images").mkdir(parents=True, exist_ok=True)
    (package_dir / "masks").mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    ds16_lesion_px: dict[str, int] = {}

    for sample in sorted(ds16, key=lambda s: s.index):
        split = ds16_side[sample.index]
        assert split in SPLITS
        manifest_rows.append(
            _emit(
                package_dir,
                PackageSample(
                    sample_id=f"ds16_{sample.index}",
                    split=split,
                    full="1",
                    source_type="ds16",
                    relpath=sample.relpath,
                    leaf_id=sample.leaf_id,
                    group_id=sample.group_id,
                    sha256=sample.sha256,
                    image=sample.image,
                    mask=_fit_mask(sample.mask),
                ),
            )
        )
        ds16_lesion_px[sample.index] = int((sample.mask == 2).sum())

    for dir_idx, sample in extra_real:
        key = f"x{dir_idx}_{sample.index}"
        manifest_rows.append(
            _emit(
                package_dir,
                PackageSample(
                    sample_id=f"ds16_{key}",
                    split="train",
                    full="1",
                    source_type="ds16",
                    relpath=sample.relpath,
                    leaf_id=sample.leaf_id,
                    group_id=sample.group_id,
                    sha256=sample.sha256,
                    image=sample.image,
                    mask=_fit_mask(sample.mask),
                ),
            )
        )
        ds16_lesion_px[key] = int((sample.mask == 2).sum())

    # Healthy base leaves, restricted to the same partition as each synthetic sample.
    healthy_rows = [
        row
        for row in train_rows
        if row["class"] == HEALTHY_CLASS and not blacklist.hits(row)
    ]
    pools: dict[str, list[HealthyLeaf]] = {split: [] for split in SPLITS}
    invalid_healthy = 0
    for row in healthy_rows:
        seg = _load_rgb(cfg.pv_root / "segmented", row["seg_relpath"])
        _require_package_size(seg, row["seg_relpath"])
        leaf = _fill_mask_holes(_leaf_mask_from_segmented(seg))
        ratio = float(leaf.mean())
        if ratio < MIN_LEAF_AREA_RATIO or ratio > MAX_LEAF_AREA_RATIO:
            invalid_healthy += 1
            continue
        pools[side_of(row)].append(
            HealthyLeaf(
                relpath=row["relpath"],
                leaf_id=row["leaf_id"],
                group_id=row["group_id"],
                sha256=row["sha256"],
                leaf_mask=leaf,
            )
        )

    moved_groups: set[str] = set()
    while not pools["devval"] and pools["train"]:
        moved = max(pools["train"], key=lambda h: h.relpath)
        moved_groups.add(moved.group_id)
        pools["devval"] = [h for h in pools["train"] if h.group_id in moved_groups]
        pools["train"] = [h for h in pools["train"] if h.group_id not in moved_groups]
        for group_id in moved_groups:
            group_side[group_id] = "devval"
    if not pools["train"] or not pools["devval"]:
        raise RuntimeError(
            "Need healthy leaves in both the train and devval partitions; "
            f"got train={len(pools['train'])}, devval={len(pools['devval'])}"
        )

    share = len(pools["train"]) / float(len(pools["train"]) + len(pools["devval"]))
    n_train = min(cfg.ds18_count - 1, max(1, round(cfg.ds18_count * share)))
    ds18_plan = {"train": n_train, "devval": cfg.ds18_count - n_train}

    extra_train_samples = [s for _, s in extra_real]
    patches = {
        "train": _collect_lesion_patches(
            [s for s in ds16 if ds16_side[s.index] == "train"] + extra_train_samples
        ),
        "devval": _collect_lesion_patches(
            [s for s in ds16 if ds16_side[s.index] == "devval"]
        ),
    }
    image_cache = _ImageCache(cfg.pv_root / "color")
    ds18_stats: dict[str, Counter[str]] = {
        "background": Counter(),
        "flags": Counter(),
        "split": Counter(),
        "source_type": Counter(),
    }
    ds18_halo_px: Counter[str] = Counter()
    lesion_outside_leaf = 0
    ds18_index = 0
    for split in SPLITS:
        pool = pools[split]
        count = ds18_plan[split]
        n_healthy = round(count * 0.20)
        for offset in range(count):
            diseased = offset >= n_healthy
            base = pool[rng.randrange(len(pool))]
            base_rgb = image_cache.get(base.relpath)
            synth = synthesize_sample(
                rng,
                nrng,
                base_rgb,
                base.leaf_mask,
                diseased=diseased,
                patches=patches[split],
                halo_as_lesion=cfg.halo_as_lesion,
                color_profile=cfg.color_profile,
            )
            lesion_outside_leaf += int(
                (synth.mask == 2).sum()
                - ((synth.mask == 2) & base.leaf_mask).sum()
            )
            ds18_index += 1
            source_type = "ds18_diseased" if diseased else "ds18_healthy"
            manifest_rows.append(
                _emit(
                    package_dir,
                    PackageSample(
                        sample_id=f"ds18_{ds18_index:04d}",
                        split=split,
                        full="1",
                        source_type=source_type,
                        relpath=base.relpath,
                        leaf_id=base.leaf_id,
                        group_id=base.group_id,
                        sha256=base.sha256,
                        image=synth.image,
                        mask=synth.mask,
                    ),
                )
            )
            background = synth.stats["background"]
            ds18_stats["background"][str(background)] += 1
            for flag in ("shadow", "fragment", "jitter", "transplant", "procedural"):
                if synth.stats[flag]:
                    ds18_stats["flags"][flag] += 1
            if int(synth.stats["halo_px"]) > 0:
                ds18_stats["flags"]["with_halo"] += 1
            ds18_halo_px["painted"] += int(synth.stats["halo_px"])
            ds18_halo_px["labelled_lesion"] += int(synth.stats["halo_labelled_px"])
            ds18_halo_px["lesion_total"] += int(synth.stats["lesion_px"])
            ds18_stats["split"][split] += 1
            ds18_stats["source_type"][source_type] += 1
    if lesion_outside_leaf != 0:
        raise AssertionError(
            f"{lesion_outside_leaf} lesion pixels fell outside the leaf mask"
        )

    ds16_relpaths = {sample.relpath for sample in ds16} | {
        sample.relpath for _, sample in extra_real
    }
    seg_candidates = [
        row
        for row in train_rows
        if row["relpath"] not in ds16_relpaths and not blacklist.hits(row)
    ]
    seg_by_side: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    for row in seg_candidates:
        seg_by_side[side_of(row)].append(row)

    seg_counts = {"train": 0, "devval": 0}
    seg_rejected = 0
    seg_index = 0
    for split, requested in (
        ("train", cfg.seg_train_count),
        ("devval", cfg.seg_devval_count),
    ):
        accepted, rejected = _sample_segmented_split(
            rng, seg_by_side[split], requested, cfg.pv_root
        )
        seg_rejected += rejected
        for row, rgb, leaf in accepted:
            seg_index += 1
            manifest_rows.append(
                _emit(
                    package_dir,
                    PackageSample(
                        sample_id=f"pvseg_{seg_index:04d}",
                        split=split,
                        full="0",
                        source_type="pv_seg_partial",
                        relpath=row["relpath"],
                        leaf_id=row["leaf_id"],
                        group_id=row["group_id"],
                        sha256=row["sha256"],
                        image=rgb,
                        mask=leaf.astype(np.uint8),
                    ),
                )
            )
            seg_counts[split] += 1

    manifest_path = _write_manifest(package_dir, manifest_rows)
    _write_zip(package_dir, zip_path)
    zip_digest = sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size

    integrity = _verify_package(package_dir, manifest_rows)
    integrity["lesion_outside_leaf"] = int(lesion_outside_leaf)

    leakage = {
        "val": blacklist.overlap(manifest_rows, "val"),
        "excluded_near_dup": blacklist.overlap(manifest_rows, "excluded_near_dup"),
        "ds17_val20": blacklist.overlap(manifest_rows, "ds17_val20"),
    }
    disjoint = _train_devval_disjoint(manifest_rows)

    ds18_rows = [r for r in manifest_rows if r["source_type"].startswith("ds18_")]
    healthy_rows_out = [r for r in ds18_rows if r["source_type"] == "ds18_healthy"]
    diseased_rows_out = [r for r in ds18_rows if r["source_type"] == "ds18_diseased"]

    def read_mask(row: dict[str, str]) -> np.ndarray:
        with Image.open(package_dir / row["mask"]) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)

    healthy_zero_lesion = all(
        int((read_mask(row) == 2).sum()) == 0 for row in healthy_rows_out
    )
    diseased_with_lesion = all(
        int((read_mask(row) == 2).sum()) > 0 for row in diseased_rows_out
    )
    healthy_share = len(healthy_rows_out) / float(len(ds18_rows)) if ds18_rows else 0.0

    with zipfile.ZipFile(zip_path) as archive:
        zip_names = archive.namelist()
    zip_root_ok = (
        "manifest.csv" in zip_names
        and sum(name.startswith("images/") for name in zip_names) == len(manifest_rows)
        and sum(name.startswith("masks/") for name in zip_names) == len(manifest_rows)
        and all(name == "manifest.csv" or name.startswith(("images/", "masks/")) for name in zip_names)
    )

    checks = {
        "manifest_columns": bool(integrity["manifest_columns_ok"]),
        "manifest_rows_expected": len(manifest_rows)
        == len(ds16) + len(extra_real) + cfg.ds18_count + seg_counts["train"] + seg_counts["devval"],
        "images_256_rgb": bool(integrity["all_images_256_rgb"]),
        "masks_256": bool(integrity["all_masks_256"]),
        "masks_values_012": bool(integrity["all_masks_values_012"]),
        "pv_masks_binary": bool(integrity["pv_masks_binary"]),
        "no_missing_files": int(integrity["missing_files"]) == 0,
        "zero_lesion_outside_leaf": lesion_outside_leaf == 0,
        "zero_val_leak": all(v == 0 for v in leakage["val"].values()),
        "zero_excluded_leak": all(v == 0 for v in leakage["excluded_near_dup"].values()),
        "zero_ds17_val_leak": all(v == 0 for v in leakage["ds17_val20"].values()),
        "train_devval_disjoint": all(v == 0 for v in disjoint.values()),
        "ds18_healthy_zero_lesion": bool(healthy_zero_lesion),
        "ds18_diseased_have_lesion": bool(diseased_with_lesion),
        "ds18_healthy_share_ok": 0.15 <= healthy_share <= 0.25,
        "pv_full_zero": all(
            row["full"] == "0"
            for row in manifest_rows
            if row["source_type"] == "pv_seg_partial"
        ),
        "ds16_all_full": all(
            row["full"] == "1"
            for row in manifest_rows
            if row["source_type"] == "ds16"
        ),
        "zip_root_layout": zip_root_ok,
    }

    synth_rng = random.Random(cfg.seed)
    synth_pick = sorted(
        (row for row in ds18_rows if row["full"] == "1"),
        key=lambda r: r["image"],
    )
    synth_sheet_rows = (
        synth_rng.sample(synth_pick, min(20, len(synth_pick))) if synth_pick else []
    )
    synth_sheet_rows.sort(key=lambda r: r["image"])
    seg_sheet_rows = [
        row for row in manifest_rows if row["source_type"] == "pv_seg_partial"
    ]
    seg_sheet_rows = (
        synth_rng.sample(seg_sheet_rows, min(20, len(seg_sheet_rows)))
        if seg_sheet_rows
        else []
    )
    seg_sheet_rows.sort(key=lambda r: r["image"])

    def lesion_pct(row: dict[str, str]) -> float:
        mask = read_mask(row)
        leaf = int((mask > 0).sum())
        if leaf <= 0:
            return 0.0
        return 100.0 * float((mask == 2).sum()) / float(leaf)

    synth_entries = [
        (
            package_dir / row["image"],
            package_dir / row["mask"],
            (
                f"{Path(row['image']).stem} {row['split']} "
                f"{row['source_type'].split('_')[-1]} L={lesion_pct(row):.1f}%"
            ),
        )
        for row in synth_sheet_rows
    ]
    seg_entries = []
    for row in seg_sheet_rows:
        mask = read_mask(row)
        area = 100.0 * float((mask > 0).sum()) / float(mask.size)
        seg_entries.append(
            (
                package_dir / row["image"],
                package_dir / row["mask"],
                f"{Path(row['image']).stem} {row['split']} area={area:.0f}%",
            )
        )
    ds16_entries = [
        (
            package_dir / row["image"],
            package_dir / row["mask"],
            f"{Path(row['image']).stem} {row['split']} L={lesion_pct(row):.1f}%",
        )
        for row in sorted(manifest_rows, key=lambda r: r["image"])
        if row["source_type"] == "ds16"
    ]

    sheet_paths = {
        "synth": gate_dir / "gate_a_synth_20.png",
        "seg": gate_dir / "gate_a_seg_20.png",
        "ds16": gate_dir / "gate_a_ds16_20.png",
    }
    _contact_sheet(synth_entries, sheet_paths["synth"])
    _contact_sheet(seg_entries, sheet_paths["seg"])
    _contact_sheet(ds16_entries, sheet_paths["ds16"])

    ds16_splits = Counter(ds16_side[s.index] for s in ds16)
    all_real_classes = sorted({s.cls for s in ds16} | {s.cls for _, s in extra_real})
    report: dict[str, object] = {
        "schema": "leaftrace.phase4.gate_a.v1",
        "seed": cfg.seed,
        "synthesis_policy": synthesis_policy(cfg),
        "out_dir": str(cfg.out_dir),
        "package_dir": str(package_dir),
        "manifest_path": str(manifest_path),
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_bytes / (1024 * 1024), 3),
        "zip_sha256": zip_digest,
        "counts": _manifest_counts(manifest_rows),
        "ds16": {
            "total": len(ds16) + len(extra_real),
            "base_total": len(ds16),
            "train": ds16_splits.get("train", 0) + len(extra_real),
            "extra_train": len(extra_real),
            "extra_real_dirs": [str(p) for p in cfg.extra_real_dirs],
            "devval": ds16_splits.get("devval", 0),
            "classes": all_real_classes,
            "lesion_px": ds16_lesion_px,
        },
        "ds18": {
            "requested": cfg.ds18_count,
            "total": len(ds18_rows),
            "plan": ds18_plan,
            "healthy": len(healthy_rows_out),
            "diseased": len(diseased_rows_out),
            "healthy_share": round(healthy_share, 4),
            "healthy_base_leaves": {
                "train": len(pools["train"]),
                "devval": len(pools["devval"]),
                "invalid_area_ratio": invalid_healthy,
            },
            "background_kinds": dict(sorted(ds18_stats["background"].items())),
            "flags": dict(sorted(ds18_stats["flags"].items())),
            "halo_px": {
                "painted": int(ds18_halo_px["painted"]),
                "labelled_lesion": int(ds18_halo_px["labelled_lesion"]),
                "lesion_total": int(ds18_halo_px["lesion_total"]),
            },
        },
        "pv_seg_partial": {
            "requested_train": cfg.seg_train_count,
            "requested_devval": cfg.seg_devval_count,
            "train": seg_counts["train"],
            "devval": seg_counts["devval"],
        },
        "split_v1": {
            "counts": split_counts,
            "blacklist_sizes": {
                source: blacklist.size(source)
                for source in ("val", "excluded_near_dup", "ds17_val20")
            },
            "ds17_val20_mapping_present": ds17_present,
        },
        "mask_integrity": integrity,
        "seg_area_filter_rejected": seg_rejected,
        "leakage": leakage,
        "train_vs_devval": disjoint,
        "gate_a_checks": checks,
        "gate_a_automated_pass": all(checks.values()),
        "contact_sheets": {key: str(value) for key, value in sheet_paths.items()},
    }
    report_path = gate_dir / "gate_a_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report["report_path"] = str(report_path)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> BuildConfig:
    parser = argparse.ArgumentParser(
        description="Build the LeafTrace Phase 4 private training package and Gate A artifacts."
    )
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--ds16-dir", type=Path, default=DEFAULT_DS16_DIR)
    parser.add_argument(
        "--extra-real-dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "Optional additional manual real-photo label folder(s) (same mapping.csv/images/masks "
            "layout as DS-16) added to split=train only; base DS-16 devval stays frozen."
        ),
    )
    parser.add_argument("--ds17-val-dir", type=Path, default=DEFAULT_DS17_VAL_DIR)
    parser.add_argument("--pv-root", type=Path, default=DEFAULT_PV_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ds18-count", type=int, default=1600)
    parser.add_argument("--seg-train-count", type=int, default=1200)
    parser.add_argument("--seg-devval-count", type=int, default=150)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--halo-as-lesion",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_HALO_AS_LESION,
        help=(
            "Label the chlorotic halo (and 1 px rim) around synthetic lesions as lesion "
            "(class 2, leaf-clipped). --no-halo-as-lesion keeps the v1 rule (halo = leaf)."
        ),
    )
    parser.add_argument(
        "--color-profile",
        choices=COLOR_PROFILES,
        default=DEFAULT_COLOR_PROFILE,
        help=(
            "Synthetic lesion colour profile. Use 'v1' together with --no-halo-as-lesion "
            "to reproduce the first package."
        ),
    )
    args = parser.parse_args(argv)
    return BuildConfig(
        split_csv=args.split_csv,
        ds16_dir=args.ds16_dir,
        extra_real_dirs=tuple(args.extra_real_dir),
        ds17_val_dir=args.ds17_val_dir,
        pv_root=args.pv_root,
        out_dir=args.out_dir,
        ds18_count=args.ds18_count,
        seg_train_count=args.seg_train_count,
        seg_devval_count=args.seg_devval_count,
        seed=args.seed,
        halo_as_lesion=args.halo_as_lesion,
        color_profile=args.color_profile,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = _parse_args(argv)
    report = build_package(cfg)
    summary = {
        "gate_a_automated_pass": report["gate_a_automated_pass"],
        "synthesis_policy": report["synthesis_policy"],
        "manifest_rows": report["counts"]["total"],
        "counts": report["counts"],
        "ds18_healthy_share": report["ds18"]["healthy_share"],
        "seg_area_filter_rejected": report["seg_area_filter_rejected"],
        "zip_path": report["zip_path"],
        "zip_size_mb": report["zip_size_mb"],
        "zip_sha256": report["zip_sha256"],
        "report_path": report["report_path"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["gate_a_automated_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

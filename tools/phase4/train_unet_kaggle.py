#!/usr/bin/env python3
"""LeafTrace Phase 4 3-class U-Net trainer for Kaggle T4 / Colab T4.

This file is standalone and copy-and-run ready: it imports only the standard
library, numpy and Pillow at module import time. ``torch``,
``segmentation_models_pytorch``, ``onnxruntime`` and ``huggingface_hub`` are
imported lazily inside the stage functions, so the pure helpers stay importable
(and unit testable) on a CPU-only machine without those packages.

Stages (``--mode``):

* ``smoke``  - random-init encoder -> ONNX export -> ORT parity/size/SHA check.
* ``gate_b`` - 32 full=1 samples overfit sanity test (loss and lesion Dice).
* ``train``  - ND-02 partial-supervision training with devval checkpointing.
* ``export`` - best.pt -> ONNX, Gate D parity, optional INT8 + manifest.
* ``all``    - smoke -> gate_b -> train -> export.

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
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

ENCODER_NAME = "tu-tf_mobilenetv3_small_100"
INPUT_SIZE = 256
NUM_CLASSES = 3
SEED = 20261127
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_WEIGHTS = (1.0, 1.0, 4.0)
OPSET_VERSION = 17
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 16
DEFAULT_PATIENCE = 10
DEFAULT_LR = 3e-4
GATE_B_SAMPLES = 32
GATE_B_STEPS = 120
GATE_B_MAX_LOSS = 0.1
GATE_B_MIN_LESION_DICE = 0.85
GATE_D_MAX_ABS_DIFF = 1e-4
GATE_D_IMAGES = 20
ALLOWED_MASK_VALUES = {0, 128, 255}
ALLOWED_MASK_012_VALUES = {0, 1, 2}
HEALTHY_FP_RATIO_CUTOFF_PCT = 1.0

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


def load_mask_012(mask_path: str | Path) -> np.ndarray:
    """Load a mask as a uint8 {0, 1, 2} label array.

    Accepts both uint8 ``{0, 1, 2}`` label maps (DS-18 package) and raw manual
    masks using ``{0, 128, 255}`` (128 -> healthy leaf, 255 -> lesion). Any
    mixed or antialiased value (e.g. 77) raises instead of being guessed.
    """
    with Image.open(Path(mask_path)) as img:
        if img.mode != "L":
            raise ValueError(f"Expected grayscale ('L') mask, got '{img.mode}': {mask_path}")
        raw = np.asarray(img, dtype=np.uint8)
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
    """Load an image as a contiguous (H, W, 3) uint8 sRGB array."""
    with Image.open(Path(image_path)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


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


def normalize_rgb(rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Resize to ``size`` square and normalize to float32 CHW ImageNet input."""
    import cv2

    src = np.asarray(rgb, dtype=np.uint8)
    if src.shape[0] != size or src.shape[1] != size:
        src = cv2.resize(src, (size, size), interpolation=cv2.INTER_LINEAR)
    x = src.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1)), dtype=np.float32)


def resize_mask(mask012: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Nearest-neighbour resize of a {0, 1, 2} label map to ``size`` square."""
    import cv2

    arr = np.asarray(mask012, dtype=np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def d4_augment(
    rgb: np.ndarray,
    mask012: np.ndarray,
    rng: np.random.Generator,
    *,
    brightness_range: tuple[float, float] = (0.8, 1.2),
) -> tuple[np.ndarray, np.ndarray]:
    """Apply D4 rot90, a horizontal flip and brightness jitter to an image/mask pair."""
    k = int(rng.integers(0, 4))
    image = np.ascontiguousarray(np.rot90(rgb, k=k))
    label = np.ascontiguousarray(np.rot90(mask012, k=k))
    if bool(rng.integers(0, 2)):
        image = np.ascontiguousarray(image[:, ::-1])
        label = np.ascontiguousarray(label[:, ::-1])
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
    ) -> None:
        self.samples = list(samples)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.size = int(size)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used for deterministic per-epoch augmentation seeding."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[object, object, object]:
        import torch

        sample = self.samples[index]
        rgb = load_rgb(sample.image)
        label = load_mask_012(sample.mask)
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            rgb, label = d4_augment(rgb, label, rng)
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


def build_model(*, pretrained: bool) -> object:
    """Create the 3-class U-Net with the verified ``tu-`` MobileNetV3 encoder."""
    smp = _smp()
    return smp.Unet(
        ENCODER_NAME,
        encoder_weights=True if pretrained else None,
        in_channels=3,
        classes=NUM_CLASSES,
    )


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

    def to_dict(self) -> dict[str, float | int]:
        return {
            "loss": round(self.loss, 6),
            "leaf_dice": round(self.leaf_dice, 6),
            "lesion_dice": round(self.lesion_dice, 6),
            "n": self.n,
            "n_lesion": self.n_lesion,
            "healthy_fp_rate": round(self.healthy_fp_rate, 6),
        }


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


def evaluate(
    model: object,
    loader: object,
    device: object,
    *,
    only_full: bool = True,
) -> EvalMetrics:
    """Run evaluation; lesion Dice covers diseased full=1 samples only.

    Healthy ``full=1`` samples (no ground-truth lesion pixels) are excluded from
    ``lesion_dice`` so their empty-mask 1.0 Dice cannot inflate it; they instead
    feed ``healthy_fp_rate`` (predicted lesion ratio > 1.0% or missing leaf).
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
    with torch.no_grad():
        for images, targets, full in loader:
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
    if n_batches == 0:
        return EvalMetrics(loss=float("nan"), leaf_dice=0.0, lesion_dice=0.0, n=0)
    return EvalMetrics(
        loss=total_loss / float(n_batches),
        leaf_dice=float(np.mean(leaf_scores)) if leaf_scores else 0.0,
        lesion_dice=float(np.mean(lesion_scores)) if lesion_scores else 0.0,
        n=n_total,
        n_lesion=n_lesion,
        healthy_fp_rate=(float(healthy_fp) / float(n_healthy)) if n_healthy else 0.0,
    )


def _make_loader(
    samples: list[Sample],
    *,
    batch_size: int,
    augment: bool,
    shuffle: bool,
    num_workers: int,
    seed: int = SEED,
) -> object:
    torch = _torch()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        LeafMaskDataset(samples, augment=augment, seed=seed),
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


def export_onnx(model: object, out_path: Path) -> Path:
    """Export a CPU eval-mode model to ONNX with the verified export settings."""
    torch = _torch()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    return out_path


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
        x = torch.from_numpy(normalize_rgb(load_rgb(sample.image), INPUT_SIZE))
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
        "n_images": len(per_image),
        "max_abs_diff": round(max_abs, 8),
        "argmax_match_rate": round(match_rate, 8),
        "max_abs_diff_limit": GATE_D_MAX_ABS_DIFF,
        "passed": bool(max_abs <= GATE_D_MAX_ABS_DIFF and match_rate == 1.0 and per_image),
        "per_image": per_image,
    }


def benchmark_onnx(model_path: Path, *, warmup: int = 10, repeats: int = 50) -> dict[str, object]:
    """Measure CPU latency percentiles and file size for an ONNX model."""
    session = _ort_session(model_path)
    feed = {"input": np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)}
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
        "size_bytes": model_path.stat().st_size,
        "size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "repeats": int(arr.size),
    }


def quantize_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Create a dynamically quantized INT8 copy of an FP32 ONNX model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    return int8_path


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def run_smoke(args: argparse.Namespace) -> dict[str, object]:
    """Random-init encoder -> ONNX export -> ORT parity, size and SHA."""
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    model = build_model(pretrained=False).eval()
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
        "encoder": ENCODER_NAME,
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
    """Overfit 32 full=1 samples and assert the loss/Dice sanity thresholds."""
    torch = _torch()
    out_dir = Path(args.out_dir)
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

    torch.manual_seed(args.seed)
    device = _device()
    model = build_model(pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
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
    while step < GATE_B_STEPS:
        for images, targets, full in loader:
            if step >= GATE_B_STEPS:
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
    report = {
        "stage": "gate_b",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_samples": len(pool),
        "steps": step,
        "lr": 1e-3,
        "optimizer": "AdamW",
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
    """ND-02 partial-supervision training with resumable last/best checkpoints."""
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    samples = discover_samples(args.data_root, exclude=tuple(args.exclude or ()))
    train_samples, dev_samples = split_train_dev(
        samples, dev_fraction=args.dev_fraction, seed=args.seed
    )
    dev_full = [s for s in dev_samples if s.full == 1]
    if not train_samples:
        raise RuntimeError(f"No training samples found under {args.data_root}")
    if not dev_full:
        raise RuntimeError("No devval full=1 samples available for checkpoint selection")

    device = _device()
    model = build_model(pretrained=True).to(device)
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
    )
    dev_loader = _make_loader(
        dev_full,
        batch_size=args.batch_size,
        augment=False,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"
    state = {"epoch": 0, "best": -1.0, "bad": 0}
    if args.resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        state = {
            "epoch": int(checkpoint.get("ep", 0)),
            "best": float(checkpoint.get("best", -1.0)),
            "bad": int(checkpoint.get("bad", 0)),
        }

    history_path = out_dir / "train_history.csv"
    new_history = not history_path.is_file() or not args.resume
    with history_path.open("w" if new_history else "a", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if new_history:
            writer.writerow(
                ["epoch", "train_loss", "val_loss", "val_lesion_dice", "val_leaf_dice", "lr", "elapsed_s"]
            )
        fp.flush()
        best_dice = state["best"]
        bad = state["bad"]
        start_epoch = state["epoch"]
        for epoch in range(start_epoch, args.epochs):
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
                    loss = nd02_loss(model(images), targets, full)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.item())
                n_batches += 1
            scheduler.step()

            train_loss = running / float(max(1, n_batches))
            metrics = evaluate(model, dev_loader, device, only_full=True)
            elapsed = time.perf_counter() - t_epoch
            writer.writerow(
                [
                    epoch + 1,
                    round(train_loss, 6),
                    round(metrics.loss, 6),
                    round(metrics.lesion_dice, 6),
                    round(metrics.leaf_dice, 6),
                    round(float(optimizer.param_groups[0]["lr"]), 8),
                    round(elapsed, 2),
                ]
            )
            fp.flush()

            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best": best_dice,
                "bad": bad,
                "ep": epoch + 1,
                "encoder": ENCODER_NAME,
                "input_size": INPUT_SIZE,
                "classes": NUM_CLASSES,
                "seed": args.seed,
            }
            if metrics.lesion_dice > best_dice:
                best_dice = metrics.lesion_dice
                bad = 0
                checkpoint.update({"best": best_dice, "bad": bad})
                torch.save(checkpoint, best_path)
            else:
                bad += 1
            checkpoint.update({"best": best_dice, "bad": bad})
            torch.save(checkpoint, last_path)

            print(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train_loss": round(train_loss, 6),
                        "val_lesion_dice": round(metrics.lesion_dice, 6),
                        "best": round(best_dice, 6),
                        "bad_epochs": bad,
                    },
                    ensure_ascii=False,
                )
            )
            if bad >= args.patience:
                print(f"Early stopping at epoch {epoch + 1} (patience={args.patience})")
                break

    report = {
        "stage": "train",
        "best_devval_lesion_dice": round(best_dice, 6),
        "devval_full1_count": len(dev_full),
        "train_count": len(train_samples),
        "epochs_run": args.epochs,
        "history_csv": str(history_path),
        "best_pt": str(best_path),
    }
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


def run_export(args: argparse.Namespace) -> dict[str, object]:
    """Best checkpoint -> ONNX -> Gate D parity, optional INT8, manifest."""
    torch = _torch()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"best.pt not found: {best_path}")

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    onnx_path = export_onnx(model, out_dir / "leaftrace_unet.onnx")
    samples = discover_samples(args.data_root, exclude=tuple(args.exclude or ()))
    train_pool, dev_pool = split_train_dev(
        samples, dev_fraction=args.dev_fraction, seed=args.seed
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

    gate_d = gate_d_parity(model, onnx_path, ordered, limit=GATE_D_IMAGES)
    gate_d.update(
        {
            "stage": "gate_d",
            "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "onnx_file": onnx_path.name,
        }
    )
    _write_json(out_dir / "gate_d_report.json", gate_d)

    fp32_bench = benchmark_onnx(onnx_path)
    int8_info: dict[str, object] | None = None
    if args.quantize_int8:
        int8_path = quantize_int8(onnx_path, out_dir / "leaftrace_unet_int8.onnx")
        int8_bench = benchmark_onnx(int8_path)
        int8_info = {
            "file": int8_path.name,
            "sha256": sha256_file(int8_path),
            "quantization": "onnxruntime.quantization.quantize_dynamic (QInt8, default op types)",
            "bench": int8_bench,
            "speedup_p50": round(fp32_bench["p50_ms"] / max(1e-9, int8_bench["p50_ms"]), 4),
            "size_ratio": round(int8_bench["size_mb"] / max(1e-9, fp32_bench["size_mb"]), 4),
        }
        _write_json(out_dir / "int8_bench.json", int8_info)

    gate_b_report = out_dir / "gate_b_report.json"
    gate_b = (
        json.loads(gate_b_report.read_text(encoding="utf-8"))
        if gate_b_report.is_file()
        else None
    )
    pip_freeze = _write_pip_freeze(out_dir)

    hf_info: dict[str, object] | None = None
    if args.upload_hf_repo:
        hf_info = _upload_to_hub(onnx_path, args.upload_hf_repo)

    manifest: dict[str, object] = {
        "model": onnx_path.name,
        "encoder": ENCODER_NAME,
        "encoder_weights": True,
        "input_size": INPUT_SIZE,
        "input_name": "input",
        "output_name": "logits",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "classes": ["background", "healthy_leaf", "lesion"],
        "class_weights": list(CLASS_WEIGHTS),
        "opset_version": OPSET_VERSION,
        "sha256": sha256_file(onnx_path),
        "size_bytes": onnx_path.stat().st_size,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 4),
        "gate_b": gate_b,
        "gate_d": gate_d,
        "bench_fp32": fp32_bench,
        "int8": int8_info,
        "pip_freeze": pip_freeze.name,
        "hf_upload": hf_info,
        "best_devval_lesion_dice": checkpoint.get("best"),
        "seed": args.seed,
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_json(out_dir / "MODEL_MANIFEST.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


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
        choices=("smoke", "gate_b", "train", "export", "all"),
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    parser.add_argument("--quantize-int8", action="store_true", help="Also export INT8 model")
    parser.add_argument("--upload-hf-repo", default=None, help="HF Hub repo id (needs HF_TOKEN)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the requested stage(s)."""
    args = build_parser().parse_args(argv)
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
        else:
            run_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

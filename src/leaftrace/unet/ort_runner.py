"""Local CPU ONNX U-Net inference runner (Phase 4).

The runner converts a 3-class U-Net (background / healthy leaf / lesion) ONNX
model into LeafTrace's 32-column ``AnalysisResult`` contract and the GUI
``MaskTriplet`` ``(work_rgb, leaf_mask, lesion_mask)`` contract.

``onnxruntime`` is imported lazily inside :meth:`UnetOnnxRunner._build_session`
so the pure preprocessing/decoding helpers stay usable (and unit testable)
without the runtime installed, and ``leaftrace.core.pipeline`` stays free of
ONNX imports.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from leaftrace.constants import WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import decode_bytes_srgb, load_image_srgb, sanitize_display_path
from leaftrace.core.letterbox import letterbox_box, letterbox_rgb
from leaftrace.core.pipeline import load_profile
from leaftrace.core.qc import compute_qc_flags
from leaftrace.core.quantify import quantify_masks
from leaftrace.core.types import (
    AnalysisResult,
    LeafSegResult,
    LesionResult,
    LoadedImage,
    RuleProfile,
)
from leaftrace.hashing import sha256_file

UNET_INPUT_SIZE = 256
# MobileNetV3-Small encoder downsamples by 32, so dynamic H/W must be a multiple of 32.
UNET_SIZE_MULTIPLE = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

UNET_ENGINE = "python_unet"
UNET_METHOD = "unet_3class"
NUM_CLASSES = 3

MULTI_LEAF_MIN_RATIO = 0.05
SPECULAR_L_MIN = 90.0
SPECULAR_CHROMA_MAX = 10.0


def _as_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    """Validate an (H, W, 3) RGB array and return a contiguous uint8 copy."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _normalize_hw(size: int | tuple[int, int]) -> tuple[int, int]:
    """Return ``(height, width)`` from a square ``int`` or an ``(h, w)`` pair."""
    if isinstance(size, tuple):
        if len(size) != 2:
            raise ValueError(f"size must be an int or (height, width), got {size!r}")
        out_h, out_w = int(size[0]), int(size[1])
    else:
        out_h = out_w = int(size)
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    return out_h, out_w


def preprocess_unet_rgb(rgb: np.ndarray, size: int | tuple[int, int] = UNET_INPUT_SIZE) -> np.ndarray:
    """Resize/normalize sRGB uint8 into contiguous float32 NCHW ImageNet input.

    ``size`` is a square side or an ``(height, width)`` pair taken from the
    ONNX input shape. Downscaling uses the shared integer area kernel
    (``resize_area_int``) so the cloud-trained model sees exactly the same
    pixels as the rule pipeline's working image; upscaling falls back to
    bilinear ``cv2.resize``.

    A source whose aspect ratio differs from ``size`` is first padded to that
    aspect with its border colour (``core.letterbox``), never stretched, which
    matches how the DS-18 training package was built. ``decode_unet_masks``
    undoes the padding.
    """
    out_h, out_w = _normalize_hw(size)
    src, _box = letterbox_rgb(_as_rgb_uint8(rgb), out_h, out_w)
    src = np.ascontiguousarray(src)
    src_h, src_w = src.shape[:2]
    if out_w <= src_w and out_h <= src_h:
        resized = resize_area_int(src, out_w, out_h)
    else:
        resized = cv2.resize(src, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = resized.astype(np.float32) / 255.0
    x = (x - mean) / std
    chw = np.transpose(x, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float32 channel softmax of (1, C, H, W) -> (C, H, W)."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {arr.shape[0]}")
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected (1, C, H, W) or (C, H, W) logits, got {arr.shape}")
    if arr.shape[0] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, got {arr.shape[0]}")

    # Same float32 steps as Rust ``unet_post::softmax`` and JS ``pipeline.softmax``:
    # exp in float64 rounded to float32 (numpy's own float32 exp differs by an ulp
    # on some values), then a left-to-right float32 sum.
    shifted = arr - np.max(arr, axis=0, keepdims=True)
    exp = np.exp(shifted.astype(np.float64)).astype(np.float32)
    denom = exp[0].copy()
    for cls in range(1, exp.shape[0]):
        denom = denom + exp[cls]
    return np.ascontiguousarray((exp / denom[None, ...]).astype(np.float32))


def _linear_taps(src_len: int, dst_len: int) -> tuple[np.ndarray, np.ndarray]:
    """cv2 INTER_LINEAR source index and float32 weight per destination pixel.

    Mirrors Rust ``unet_post::linear_taps`` and JS ``pipeline.linearTaps``: the
    position is computed in float64 and rounded to float32, edges are clamped
    (index 0 / ``src_len - 1`` with weight 0).
    """
    scale = 1.0 / (dst_len / src_len)
    pos = ((np.arange(dst_len, dtype=np.float64) + 0.5) * scale - 0.5).astype(np.float32)
    base = np.floor(pos)
    frac = (pos - base).astype(np.float32)
    idx = base.astype(np.int64)
    low = idx < 0
    frac[low] = 0.0
    idx[low] = 0
    high = idx >= src_len - 1
    frac[high] = 0.0
    idx[high] = src_len - 1
    return idx, frac


def resize_bilinear_f32_crop(
    src: np.ndarray,
    width: int,
    height: int,
    top: int,
    left: int,
    crop_h: int,
    crop_w: int,
) -> np.ndarray:
    """Bilinear float32 resize of one channel to ``width x height``, returning a crop.

    Deterministic port of Rust ``unet_post::resize_bilinear_f32_crop``: horizontal
    pass ``s0 * (1 - fx) + s1 * fx`` then vertical pass ``(1 - fy) * r0 + fy * r1``,
    every product and sum rounded to float32 (numpy never fuses multiply-add).
    ``cv2.resize`` is not used here because opencv-python routes float32
    INTER_LINEAR through Intel IPP, whose rounding differs from this order and
    from one CPU dispatch level (SSE4.2 / AVX2 / AVX-512) to another.
    """
    arr = np.asarray(src, dtype=np.float32)
    src_h, src_w = arr.shape
    x_idx, x_frac = _linear_taps(src_w, width)
    y_idx, y_frac = _linear_taps(src_h, height)
    x_idx = x_idx[left : left + crop_w]
    x_frac = x_frac[left : left + crop_w]
    x_next = np.minimum(x_idx + 1, src_w - 1)
    a0 = (np.float32(1.0) - x_frac).astype(np.float32)
    rows = (arr[:, x_idx] * a0 + arr[:, x_next] * x_frac).astype(np.float32)
    y_idx = y_idx[top : top + crop_h]
    b1 = y_frac[top : top + crop_h][:, None]
    b0 = (np.float32(1.0) - b1).astype(np.float32)
    y_next = np.minimum(y_idx + 1, src_h - 1)
    out = b0 * rows[y_idx] + b1 * rows[y_next]
    return np.ascontiguousarray(out, dtype=np.float32)


def upsample_probs(probs: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Map (C, h, w) model-resolution maps back onto an ``out_h x out_w`` image.

    Inverse of the letterbox in ``preprocess_unet_rgb``: bilinear resize to the
    padded canvas of the original image, then crop the original box. Without
    padding this is a plain bilinear resize. The arithmetic is the same float32
    order as the Rust core, so Python, Rust and WASM give bit-identical maps.
    """
    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) probabilities, got shape {arr.shape}")
    in_h, in_w = arr.shape[1:]
    box = letterbox_box(out_h, out_w, in_h, in_w)
    if (in_h, in_w) == (out_h, out_w):
        return arr
    up = np.empty((arr.shape[0], out_h, out_w), dtype=np.float32)
    for cls in range(arr.shape[0]):
        up[cls] = resize_bilinear_f32_crop(
            arr[cls], box.pad_w, box.pad_h, box.top, box.left, out_h, out_w
        )
    return up


def decode_unet_masks(
    probs: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    lesion_lo_thr: float = 0.65,
    lesion_hi_thr: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Upsample class probabilities and decode nested leaf/lesion tier masks.

    Returns ``(leaf_mask, mask_lo, mask_mid, mask_hi, confidence_map)`` where
    ``mask_lo <= mask_mid <= mask_hi <= leaf_mask`` pixelwise and confidence is
    the per-pixel max class probability in ``[0.0, 1.0]``.
    """
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"out_h/out_w must be positive, got ({out_h}, {out_w})")
    if not (0.0 <= lesion_hi_thr <= lesion_lo_thr <= 1.0):
        raise ValueError(
            "Expected 0 <= lesion_hi_thr <= lesion_lo_thr <= 1, got "
            f"({lesion_hi_thr}, {lesion_lo_thr})"
        )

    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected (1, C, H, W) or (C, H, W) probabilities, got {arr.shape}")
    if arr.shape[0] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, got {arr.shape[0]}")

    up = upsample_probs(arr, out_h, out_w)

    pred = np.argmax(up, axis=0)
    leaf_mask = (pred == 1) | (pred == 2)
    p_lesion = up[2]

    mask_mid = (pred == 2) & leaf_mask
    mask_lo = mask_mid & (p_lesion >= lesion_lo_thr)
    mask_hi = leaf_mask & ((pred == 2) | (p_lesion >= lesion_hi_thr))

    confidence = np.clip(np.max(up, axis=0), 0.0, 1.0).astype(np.float32)
    return (
        np.ascontiguousarray(leaf_mask, dtype=bool),
        np.ascontiguousarray(mask_lo, dtype=bool),
        np.ascontiguousarray(mask_mid, dtype=bool),
        np.ascontiguousarray(mask_hi, dtype=bool),
        np.ascontiguousarray(confidence),
    )


def _io_name(session: object, getter: str, fallback: str) -> str:
    """Read the first input/output name from a session object, falling back safely."""
    fn = getattr(session, getter, None)
    if not callable(fn):
        return fallback
    try:
        items = list(cast("Any", fn)())
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # pragma: no cover - defensive against exotic session stubs
        return fallback
    if not items:
        return fallback
    name = getattr(items[0], "name", None)
    return str(name) if name else fallback


def _session_input_shape(session: object) -> tuple[object, ...] | None:
    """Return the first input's declared shape, or ``None`` when unavailable."""
    fn = getattr(session, "get_inputs", None)
    if not callable(fn):
        return None
    try:
        items = list(cast("Any", fn)())
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    if not items:
        return None
    shape = getattr(items[0], "shape", None)
    if shape is None:
        return None
    try:
        return tuple(shape)
    except TypeError:
        return None


def _static_dim(value: object) -> int | None:
    """A positive integer axis length, or ``None`` for symbolic/unknown axes."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    dim = int(value)
    return dim if dim > 0 else None


def resolve_unet_input_hw(
    session: object,
    input_size: int | None = None,
) -> tuple[int, int]:
    """Pick the ``(height, width)`` fed to the ONNX model.

    Fixed ``[1, 3, H, W]`` inputs (256/384/512 exports) are used as declared.
    Symbolic axes (``'height'``/``'width'`` or ``None`` from a dynamic-H/W
    export) take ``input_size`` (default ``UNET_INPUT_SIZE``), which must be
    a multiple of ``UNET_SIZE_MULTIPLE``. Sessions without shape metadata keep
    the v1 256x256 behaviour.
    """
    if input_size is not None:
        requested = int(input_size)
        if requested <= 0 or requested % UNET_SIZE_MULTIPLE != 0:
            raise ValueError(
                f"input_size must be a positive multiple of {UNET_SIZE_MULTIPLE}, "
                f"got {input_size!r}"
            )
    else:
        requested = None

    shape = _session_input_shape(session)
    if shape is None:
        side = UNET_INPUT_SIZE if requested is None else requested
        return side, side
    if len(shape) != 4:
        raise ValueError(f"Expected a 4-D [N, 3, H, W] model input, got shape {list(shape)}")
    channels = _static_dim(shape[1])
    if channels is not None and channels != 3:
        raise ValueError(f"Expected 3 input channels, got shape {list(shape)}")

    fixed_h, fixed_w = _static_dim(shape[2]), _static_dim(shape[3])
    fallback = UNET_INPUT_SIZE if requested is None else requested
    if requested is not None:
        for fixed in (fixed_h, fixed_w):
            if fixed is not None and fixed != requested:
                raise ValueError(
                    f"input_size={requested} conflicts with fixed model input {list(shape)}"
                )
    return (
        fixed_h if fixed_h is not None else fallback,
        fixed_w if fixed_w is not None else fallback,
    )


def _multi_leaf_count(leaf_mask: np.ndarray) -> int:
    """Count 8-connected leaf components covering at least 5% of total leaf area."""
    leaf_px = int(np.sum(leaf_mask))
    if leaf_px == 0:
        return 0
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        leaf_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(np.sum(areas >= MULTI_LEAF_MIN_RATIO * float(leaf_px)))


def _specular_ratio(lab: np.ndarray, leaf_mask: np.ndarray) -> float:
    """Fraction of leaf pixels that are bright and near-neutral (specular highlights)."""
    leaf_px = int(np.sum(leaf_mask))
    if leaf_px == 0:
        return 0.0
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    specular = (lab[..., 0] > SPECULAR_L_MIN) & (chroma < SPECULAR_CHROMA_MAX)
    return float(np.sum(specular & leaf_mask)) / float(leaf_px)


class UnetOnnxRunner:
    """CPU ONNX Runtime U-Net engine producing AnalysisResult + MaskTriplet."""

    def __init__(
        self,
        model_path: str | Path,
        profile: RuleProfile | None = None,
        *,
        intra_op_num_threads: int | None = None,
        session: object | None = None,
        model_sha: str | None = None,
        input_size: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.profile = profile if profile is not None else load_profile()

        if model_sha is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"U-Net ONNX model not found: {self.model_path}")
            model_sha = sha256_file(self.model_path)
        digest = str(model_sha).strip().lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"model_sha must be a 64-char SHA-256 hex digest, got {model_sha!r}")
        self.model_sha = digest
        self.model_sha16 = digest[:16]

        self.intra_op_num_threads = (
            None if intra_op_num_threads is None else int(intra_op_num_threads)
        )
        self._session = session if session is not None else self._build_session()
        self._input_name = _io_name(self._session, "get_inputs", "input")
        self._output_name = _io_name(self._session, "get_outputs", "logits")
        self.input_hw = resolve_unet_input_hw(self._session, input_size)

    def _build_session(self) -> object:
        """Create the CPU-only ORT session (``onnxruntime`` imported lazily)."""
        import onnxruntime as ort

        so = ort.SessionOptions()
        if self.intra_op_num_threads is not None:
            so.intra_op_num_threads = self.intra_op_num_threads
        return ort.InferenceSession(
            str(self.model_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def _run_session(self, tensor: np.ndarray) -> np.ndarray:
        """Run one forward pass and return the raw logits array."""
        session = cast("Any", self._session)
        outputs = session.run([self._output_name], {self._input_name: tensor})
        return np.asarray(outputs[0])

    def _analyze_core(
        self,
        rgb: np.ndarray,
        *,
        file_path: str = "memory://image.png",
        file_sha256: str = "",
        sample_id: str = "",
        leaf_id: str = "",
        condition: str = "default",
        run_id: str = "",
        image_w: int | None = None,
        image_h: int | None = None,
        decode_resize_ms: float = 0.0,
    ) -> tuple[AnalysisResult, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """Shared analysis path returning (result, MaskTriplet, confidence map)."""
        src = _as_rgb_uint8(rgb)
        src_h, src_w = src.shape[:2]
        orig_w = src_w if image_w is None else int(image_w)
        orig_h = src_h if image_h is None else int(image_h)

        tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
        t_resize0 = time.perf_counter()
        work_rgb = (
            resize_area_int(src, tw, th) if (tw, th) != (src_w, src_h) else src
        )
        resize_ms = (time.perf_counter() - t_resize0) * 1000.0

        t0 = time.perf_counter()
        tensor = preprocess_unet_rgb(work_rgb, size=self.input_hw)
        t_infer0 = time.perf_counter()
        logits = self._run_session(tensor)
        ort_infer_ms = (time.perf_counter() - t_infer0) * 1000.0

        probs = softmax_logits(logits)
        leaf_mask, mask_lo, mask_mid, mask_hi, confidence = decode_unet_masks(probs, th, tw)

        lab = rgb_to_lab(work_rgb)
        leaf_seg = LeafSegResult(
            mask=leaf_mask,
            method_used=UNET_METHOD,
            multi_leaf_count=_multi_leaf_count(leaf_mask),
            fallback_used=False,
        )
        specular_ratio = _specular_ratio(lab, leaf_mask)
        lesion = LesionResult(
            mask_lo=mask_lo,
            mask_mid=mask_mid,
            mask_hi=mask_hi,
            specular_ratio=specular_ratio,
            otsu_eta=0.0,
            gate_zeroed=False,
        )
        quant = quantify_masks(leaf_mask, mask_lo, mask_mid, mask_hi)
        qc_flags = compute_qc_flags(work_rgb, lab, leaf_seg, lesion, quant, self.profile)
        analyze_ms = (time.perf_counter() - t0) * 1000.0

        leaf_any = bool(np.any(leaf_mask))
        mean_confidence = (
            float(np.mean(confidence[leaf_mask])) if leaf_any else float(np.mean(confidence))
        )

        extra: dict[str, object] = {
            "decode_resize_ms": round(decode_resize_ms + resize_ms, 3),
            "ort_infer_ms": round(ort_infer_ms, 3),
            "mean_confidence": round(mean_confidence, 4),
            "model_filename": self.model_path.name,
            "model_sha16": self.model_sha16,
            "profile_version": self.profile.version,
            "specular_ratio": round(specular_ratio, 4),
            "multi_leaf_count": leaf_seg.multi_leaf_count,
            "intra_op_num_threads": self.intra_op_num_threads,
        }
        if self.input_hw != (UNET_INPUT_SIZE, UNET_INPUT_SIZE):
            # Only non-default (384/512/dynamic) models add this key, so v1 256
            # records keep their exact extra_json layout.
            extra["unet_input_hw"] = [self.input_hw[0], self.input_hw[1]]

        result = AnalysisResult(
            result_id=uuid.uuid4().hex[:16],
            run_id=run_id or uuid.uuid4().hex[:12],
            ts_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            file_path=sanitize_display_path(file_path),
            file_sha256=file_sha256 or hashlib.sha256(work_rgb.tobytes()).hexdigest(),
            sample_id=sample_id,
            leaf_id=leaf_id,
            condition=condition,
            leaf_method=UNET_METHOD,
            lesion_method=UNET_METHOD,
            params_hash=self.profile.params_hash,
            image_w=orig_w,
            image_h=orig_h,
            work_w=tw,
            work_h=th,
            status=quant.status,
            error_code="",
            leaf_px=quant.leaf_px,
            lesion_px=quant.lesion_px,
            ratio_pct=quant.ratio_pct,
            ratio_lo=quant.ratio_lo,
            ratio_hi=quant.ratio_hi,
            lesion_count=quant.lesion_count,
            grade=quant.grade,
            qc_flags=qc_flags,
            analyze_ms=analyze_ms,
            engine=UNET_ENGINE,
            model_sha=self.model_sha,
            extra=extra,
        )
        triplet = (
            np.ascontiguousarray(work_rgb),
            np.asarray(leaf_mask, dtype=bool),
            np.asarray(mask_mid, dtype=bool),
        )
        return result, triplet, confidence

    def analyze_with_masks(
        self,
        rgb: np.ndarray,
        *,
        file_path: str = "memory://image.png",
        file_sha256: str = "",
        sample_id: str = "",
        leaf_id: str = "",
        condition: str = "default",
        run_id: str = "",
        image_w: int | None = None,
        image_h: int | None = None,
        decode_resize_ms: float = 0.0,
        return_confidence: bool = False,
    ) -> (
        tuple[AnalysisResult, tuple[np.ndarray, np.ndarray, np.ndarray]]
        | tuple[AnalysisResult, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    ):
        """Analyze an sRGB array and return (result, (work_rgb, leaf, lesion))."""
        result, triplet, confidence = self._analyze_core(
            rgb,
            file_path=file_path,
            file_sha256=file_sha256,
            sample_id=sample_id,
            leaf_id=leaf_id,
            condition=condition,
            run_id=run_id,
            image_w=image_w,
            image_h=image_h,
            decode_resize_ms=decode_resize_ms,
        )
        if return_confidence:
            return result, triplet, confidence
        return result, triplet

    def analyze_with_confidence(
        self,
        rgb: np.ndarray,
        **kwargs: object,
    ) -> tuple[AnalysisResult, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """Analyze an sRGB array, additionally returning the per-pixel confidence map."""
        result, triplet, confidence = self._analyze_core(rgb, **kwargs)  # type: ignore[arg-type]
        return result, triplet, confidence

    def analyze_image(
        self,
        source: str | Path | bytes | LoadedImage,
        *,
        display_path: str = "image",
        sample_id: str = "",
        leaf_id: str = "",
        condition: str = "default",
        run_id: str = "",
    ) -> AnalysisResult:
        """Analyze an image path, raw bytes, or LoadedImage with pipeline-style errors."""
        rid = run_id or uuid.uuid4().hex[:12]
        try:
            t_dec0 = time.perf_counter()
            if isinstance(source, LoadedImage):
                loaded = source
            elif isinstance(source, bytes):
                loaded = decode_bytes_srgb(source, display_path)
            else:
                p = Path(source)
                loaded = load_image_srgb(
                    p, rel_display_path=display_path if display_path != "image" else p.name
                )
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        except ValueError as exc:
            code = str(exc).split(":", 1)[0]
            return AnalysisResult(
                result_id=uuid.uuid4().hex[:16],
                run_id=rid,
                ts_utc=datetime.now(UTC).isoformat(timespec="seconds"),
                file_path=sanitize_display_path(display_path),
                file_sha256="",
                sample_id=sample_id,
                leaf_id=leaf_id,
                condition=condition,
                leaf_method=UNET_METHOD,
                lesion_method=UNET_METHOD,
                params_hash=self.profile.params_hash,
                image_w=0,
                image_h=0,
                work_w=0,
                work_h=0,
                status="error",
                error_code=code,
                leaf_px=0,
                lesion_px=0,
                ratio_pct=None,
                ratio_lo=None,
                ratio_hi=None,
                lesion_count=0,
                grade=None,
                qc_flags=(),
                analyze_ms=0.0,
                engine=UNET_ENGINE,
                model_sha=self.model_sha,
                extra={"error_detail": str(exc)},
            )

        result, _, _ = self._analyze_core(
            loaded.rgb,
            file_path=loaded.file_path,
            file_sha256=loaded.file_sha256,
            sample_id=sample_id,
            leaf_id=leaf_id,
            condition=condition,
            run_id=rid,
            image_w=loaded.image_w,
            image_h=loaded.image_h,
            decode_resize_ms=decode_ms,
        )
        extra = dict(result.extra)
        extra["exif_orientation"] = loaded.exif_orientation
        extra["src_mode"] = loaded.src_mode
        extra["has_icc_profile"] = loaded.has_icc_profile
        return AnalysisResult(**{**result.__dict__, "extra": extra})

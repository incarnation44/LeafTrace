"""Pure Python single-image analysis pipeline (decode/resize isolated from core timing)."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from leaftrace.constants import WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import decode_bytes_srgb, load_image_srgb, sanitize_display_path
from leaftrace.core.leaf_seg import segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.qc import compute_qc_flags
from leaftrace.core.quantify import quantify_masks
from leaftrace.core.types import AnalysisResult, LoadedImage, RuleProfile
from leaftrace.paths import assert_safe_path


def _default_profile_path() -> Path:
    candidates = [
        Path(__file__).resolve().parents[3] / "profiles" / "tomato_v1.json",
        Path.cwd() / "profiles" / "tomato_v1.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Could not locate profiles/tomato_v1.json")


def load_profile(path: str | Path | None = None) -> RuleProfile:
    """Load rule calibration profile JSON and compute its params_hash."""
    profile_path = Path(path) if path is not None else _default_profile_path()
    raw = profile_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    params_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return RuleProfile(
        version=str(data["version"]),
        params_hash=params_hash,
        healthy_mu_a=float(data["healthy_mu_a"]),
        healthy_mu_b=float(data["healthy_mu_b"]),
        healthy_cov_aa=float(data["healthy_cov_aa"]),
        healthy_cov_ab=float(data["healthy_cov_ab"]),
        healthy_cov_bb=float(data["healthy_cov_bb"]),
        d2_ladder=tuple(float(v) for v in data["d2_ladder"]),
        q_index=int(data["q_index"]),
        morph_kernel=int(data["morph_kernel"]),
        gate_ratio_max=float(data["gate_ratio_max"]),
        gate_eta_min=float(data["gate_eta_min"]),
        blur_laplacian_p01=float(data["blur_laplacian_p01"]),
        bg_lab_std_p99=float(data["bg_lab_std_p99"]),
        lesion_mode=str(data.get("lesion_mode", "mahalanobis")),
        hue_ladder=tuple(float(v) for v in data.get("hue_ladder", (15.0929, 17.7638, 20.4851, 27.4400, 34.1220))),
    )


def analyze_rgb_array(
    rgb: np.ndarray,
    profile: RuleProfile,
    *,
    file_path: str = "memory://image.png",
    file_sha256: str = "",
    sample_id: str = "",
    leaf_id: str = "",
    condition: str = "default",
    leaf_method: str = "border_mad16",
    run_id: str = "",
    image_w: int | None = None,
    image_h: int | None = None,
    decode_resize_ms: float = 0.0,
) -> AnalysisResult:
    """Analyze a normalized sRGB uint8 array with timing isolated to core steps."""
    src_h, src_w = rgb.shape[:2]
    orig_w = image_w if image_w is not None else src_w
    orig_h = image_h if image_h is not None else src_h
    tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
    t_resize0 = time.perf_counter()
    work_rgb = resize_area_int(rgb, tw, th) if (tw, th) != (src_w, src_h) else rgb
    resize_ms = (time.perf_counter() - t_resize0) * 1000.0

    t0 = time.perf_counter()
    lab = rgb_to_lab(work_rgb)
    leaf_seg = segment_leaf(work_rgb, lab, method=leaf_method)
    lesion = detect_lesions(lab, leaf_seg.mask, profile)
    quant = quantify_masks(leaf_seg.mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
    qc_flags = compute_qc_flags(work_rgb, lab, leaf_seg, lesion, quant, profile)
    analyze_ms = (time.perf_counter() - t0) * 1000.0

    return AnalysisResult(
        result_id=uuid.uuid4().hex[:16],
        run_id=run_id or uuid.uuid4().hex[:12],
        ts_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        file_path=sanitize_display_path(file_path),
        file_sha256=file_sha256 or hashlib.sha256(work_rgb.tobytes()).hexdigest(),
        sample_id=sample_id,
        leaf_id=leaf_id,
        condition=condition,
        leaf_method=leaf_seg.method_used,
        lesion_method=f"{profile.lesion_mode}_q{profile.q_index}",
        params_hash=profile.params_hash,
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
        engine="python_rule",
        model_sha=None,
        extra={
            "decode_resize_ms": round(decode_resize_ms + resize_ms, 3),
            "border_fallback": leaf_seg.fallback_used,
            "otsu_eta": round(lesion.otsu_eta, 4),
            "specular_ratio": round(lesion.specular_ratio, 4),
            "profile_version": profile.version,
        },
    )


def analyze_image(
    source: str | Path | bytes | LoadedImage,
    profile: RuleProfile | None = None,
    *,
    display_path: str = "image",
    sample_id: str = "",
    leaf_id: str = "",
    condition: str = "default",
    leaf_method: str = "border_mad16",
    run_id: str = "",
) -> AnalysisResult:
    """Analyze an image path, raw bytes, or LoadedImage into a 32-column AnalysisResult."""
    prof = profile if profile is not None else load_profile()
    rid = run_id or uuid.uuid4().hex[:12]
    try:
        t_dec0 = time.perf_counter()
        if isinstance(source, LoadedImage):
            loaded = source
        elif isinstance(source, bytes):
            loaded = decode_bytes_srgb(source, display_path)
        else:
            p = Path(source)
            assert_safe_path(p)
            loaded = load_image_srgb(p, rel_display_path=display_path if display_path != "image" else p.name)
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
            leaf_method=leaf_method,
            lesion_method=f"{prof.lesion_mode}_q{prof.q_index}",
            params_hash=prof.params_hash,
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
            engine="python_rule",
            model_sha=None,
            extra={"error_detail": str(exc)},
        )

    res = analyze_rgb_array(
        loaded.rgb,
        prof,
        file_path=loaded.file_path,
        file_sha256=loaded.file_sha256,
        sample_id=sample_id,
        leaf_id=leaf_id,
        condition=condition,
        leaf_method=leaf_method,
        run_id=rid,
        image_w=loaded.image_w,
        image_h=loaded.image_h,
        decode_resize_ms=decode_ms,
    )
    extra = dict(res.extra)
    extra["exif_orientation"] = loaded.exif_orientation
    extra["src_mode"] = loaded.src_mode
    extra["has_icc_profile"] = loaded.has_icc_profile
    return AnalysisResult(
        **{**res.__dict__, "extra": extra},
    )

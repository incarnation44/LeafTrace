"""Pure NumPy/OpenCV rendering, lighting simulation, and mask-aware analysis helpers."""
from __future__ import annotations

import hashlib
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from leaftrace.constants import DISCLAIMER_CODE, WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import sanitize_display_path
from leaftrace.core.leaf_seg import segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from leaftrace.core.qc import compute_qc_flags
from leaftrace.core.quantify import quantify_masks
from leaftrace.core.types import AnalysisResult, RuleProfile
from leaftrace.paths import work_root

DISCLAIMER_SHORT = (
    f"[{DISCLAIMER_CODE}] 본 프로그램은 병해 진단 도구가 아닌 "
    "잎 변색·병반 면적 정량 도구입니다."
)

DISCLAIMER_FULL = (
    f"고지 코드: {DISCLAIMER_CODE}\n"
    "1. 본 소프트웨어(LeafTrace)는 식물의 병해명 판정, 병인 진단 또는 방제·농약 처방을 "
    "목적으로 하는 진단 도구가 아니며, 촬영된 잎 이미지에서 색차 기반 변색·병반 영역의 "
    "상대 면적 비율(%)과 개수를 정량화하는 참고용 계측 도구입니다.\n"
    "2. 정량 결과는 조명(저조도·보라 LED 등), 반사광, 배경 균일도, 초점 흐림 및 "
    "촬영 각도에 따라 변동될 수 있으므로 QC 경고 배지(9종)와 민감도 구간(ratio_lo~ratio_hi)을 "
    "반드시 함께 확인해야 합니다.\n"
    "3. 최종 생육 판단 및 농작업 결정은 현장 관찰과 농업 전문가의 검토를 기준으로 수행하십시오."
)

LIGHTING_MODES: tuple[str, ...] = ("original", "low_light", "purple_led", "grayscale")

LIGHTING_LABELS: dict[str, str] = {
    "original": "원본",
    "low_light": "저조도",
    "purple_led": "보라 LED",
    "grayscale": "흑백",
}

ENGINE_LABELS: dict[str, str] = {
    "python_rule": "규칙 엔진 (python_rule)",
    "python_unet": "U-Net 엔진 (python_unet)",
    "compare_both": "규칙 ↔ U-Net 나란히 비교",
}

RIGHT_VIEW_MODES: tuple[str, ...] = ("diff", "confidence")

RIGHT_VIEW_LABELS: dict[str, str] = {
    "diff": "불일치 맵",
    "confidence": "U-Net 확신도 맵",
}

DEFAULT_UNET_MODEL_CANDIDATES: tuple[Path, ...] = (
    work_root() / "phase4" / "kaggle_out" / "leaftrace_unet.onnx",
    work_root() / "phase4" / "leaftrace_unet.onnx",
)

QC_FLAG_DESCRIPTIONS: dict[str, str] = {
    "BLUR": "초점 흐림 의심 (Laplacian 분산 기준 미만)",
    "OVEREXP": "과노출 영역 과다 (잎 내부 포화 픽셀 > 2%)",
    "LOW_CHROMA": "저채도 입력 (흑백 또는 무채색에 가까움)",
    "SPECULAR": "강한 반사광 영역 감지 (> 2%)",
    "MULTI_LEAF": "다중 잎 객체 감지 (면적 5% 이상 객체 2개 이상)",
    "BG_NONUNIFORM": "배경 불균일 (배경 Lab 표준편차 합 초과)",
    "LEAF_TOUCHES_BORDER": "잎 영역이 이미지 테두리에 닿아 잘림 가능",
    "GRADE_AMBIG": "민감도 구간(lo~hi)이 등급 경계에 걸침",
    "GATE_ZEROED": "단봉 분포 게이트로 미세 오탐 억제 적용됨",
}

ERROR_GUIDANCE: dict[str, str] = {
    "ERR_DECODE_FAILED": (
        "이미지 파일을 디코딩할 수 없습니다. 손상되었거나 지원하지 않는 형식입니다. "
        "정상적인 PNG/JPG/BMP 이미지를 선택하세요."
    ),
    "ERR_IMAGE_TOO_SMALL": (
        "이미지 해상도가 너무 작습니다(최소 짧은 변 64px 이상 필요). "
        "더 높은 해상도의 이미지를 사용하세요."
    ),
    "ERR_IMAGE_TOO_LARGE": (
        "이미지 해상도가 허용 최대치(긴 변 8192px)를 초과합니다. "
        "크기를 줄인 뒤 다시 불러오세요."
    ),
    "ERR_FILE_READ": (
        "파일을 읽을 수 없습니다. 파일 존재 여부와 읽기 권한을 확인하세요."
    ),
}

MaskTriplet = tuple[np.ndarray, np.ndarray, np.ndarray]
EngineRunner = Callable[..., tuple[AnalysisResult, MaskTriplet]]


@dataclass(frozen=True)
class DS11CheckSummary:
    """Summary of running the 55-case synthetic DS-11 self-check suite."""

    total: int
    passed: int
    failed: int
    elapsed_ms: float
    failures: tuple[str, ...]
    category_counts: dict[str, int]


def format_error_guidance(error_code: str, detail: str = "") -> str:
    """Return Korean user guidance for an error_code raised by core image loading."""
    code = error_code.split(":", 1)[0].strip()
    base = ERROR_GUIDANCE.get(
        code,
        "이미지를 처리하는 중 오류가 발생했습니다. 파일 형식과 경로를 확인하세요.",
    )
    if detail:
        return f"[{code or 'ERROR'}] {base} (세부: {detail})"
    return f"[{code or 'ERROR'}] {base}"


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def apply_lighting_mode(rgb: np.ndarray, mode: str) -> np.ndarray:
    """Apply live-demo lighting transform and return a contiguous RGB uint8 array."""
    src = _validate_rgb(rgb)
    if mode not in LIGHTING_MODES:
        raise ValueError(f"Unknown lighting mode '{mode}'. Expected one of {LIGHTING_MODES}")

    if mode == "original":
        return np.ascontiguousarray(src.copy())

    rgb_f = src.astype(np.float32)
    if mode == "low_light":
        norm = rgb_f / 255.0
        dark = np.power(np.clip(norm, 0.0, 1.0), 1.35) * 0.62 * 255.0
        return np.ascontiguousarray(np.clip(np.rint(dark), 0, 255).astype(np.uint8))

    if mode == "purple_led":
        out = np.empty_like(rgb_f)
        out[..., 0] = rgb_f[..., 0] * 1.15 + 18.0
        out[..., 1] = rgb_f[..., 1] * 0.60
        out[..., 2] = rgb_f[..., 2] * 1.25 + 24.0
        return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))

    # grayscale
    luma = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    gray_u8 = np.clip(np.rint(luma), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.stack((gray_u8, gray_u8, gray_u8), axis=-1))


def _mask_outline(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Return a boolean border mask around foreground pixels."""
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=bool)
    u8 = mask.astype(np.uint8)
    ksize = max(3, 2 * thickness + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(u8, kernel)
    return (u8 > 0) & (eroded == 0)


def render_accessible_overlay(
    rgb: np.ndarray,
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
    opacity: float = 0.45,
) -> np.ndarray:
    """Render a colorblind-safe overlay with leaf outline and hatched lesion region."""
    src = _validate_rgb(rgb)
    h, w = src.shape[:2]
    leaf = np.asarray(leaf_mask, dtype=bool)
    lesion = np.asarray(lesion_mask, dtype=bool)
    if leaf.shape != (h, w) or lesion.shape != (h, w):
        raise ValueError(
            f"Mask shapes {leaf.shape}, {lesion.shape} must match image {(h, w)}"
        )

    alpha = float(np.clip(opacity, 0.0, 1.0))
    canvas = src.astype(np.float32)

    # Subtle teal tint on leaf region (Okabe-Ito bluish green)
    leaf_tint = np.array([0.0, 158.0, 115.0], dtype=np.float32)
    leaf_alpha = alpha * 0.25
    if np.any(leaf):
        canvas[leaf] = canvas[leaf] * (1.0 - leaf_alpha) + leaf_tint * leaf_alpha

    # Stronger vermilion tint on lesion region (Okabe-Ito vermilion)
    lesion_tint = np.array([213.0, 94.0, 0.0], dtype=np.float32)
    if np.any(lesion):
        canvas[lesion] = canvas[lesion] * (1.0 - alpha) + lesion_tint * alpha

    out = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    # Diagonal high-contrast hatch pattern inside lesion_mask (visible even in grayscale)
    if np.any(lesion):
        yy, xx = np.indices((h, w))
        diag = (yy + xx) % 8
        hatch_light = lesion & (diag < 2)
        hatch_dark = lesion & (diag == 2)
        out[hatch_light] = (255, 250, 220)
        out[hatch_dark] = (40, 20, 10)

    # Leaf contour outline: dark halo + crisp sky-blue outline
    leaf_border = _mask_outline(leaf, thickness=2)
    if np.any(leaf_border):
        out[leaf_border] = (0, 114, 178)

    # Lesion contour outline: bright yellow-orange outline
    lesion_border = _mask_outline(lesion, thickness=2)
    if np.any(lesion_border):
        out[lesion_border] = (240, 228, 66)

    return np.ascontiguousarray(out)


def render_diff_map(
    rgb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    opacity: float = 0.65,
) -> np.ndarray:
    """Render disagreement map: Agreement (green), A-only (blue), B-only (orange)."""
    src = _validate_rgb(rgb)
    h, w = src.shape[:2]
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != (h, w) or b.shape != (h, w):
        raise ValueError(f"Mask shapes {a.shape}, {b.shape} must match image {(h, w)}")

    alpha = float(np.clip(opacity, 0.0, 1.0))
    rgb_f = src.astype(np.float32)
    luma = (
        0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    )[..., None]
    # Slightly dim and desaturate backdrop so agreement/disagreement pops cleanly
    canvas = (0.55 * luma + 0.45 * rgb_f) * 0.78

    agree = a & b
    a_only = a & (~b)
    b_only = (~a) & b

    green = np.array([25.0, 175.0, 95.0], dtype=np.float32)
    blue = np.array([35.0, 120.0, 235.0], dtype=np.float32)
    orange = np.array([238.0, 105.0, 28.0], dtype=np.float32)

    if np.any(agree):
        canvas[agree] = canvas[agree] * (1.0 - alpha) + green * alpha
    if np.any(a_only):
        canvas[a_only] = canvas[a_only] * (1.0 - alpha) + blue * alpha
    if np.any(b_only):
        canvas[b_only] = canvas[b_only] * (1.0 - alpha) + orange * alpha

    out = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    # Distinct hatch directions on disagreements for colorblind readability
    if np.any(a_only) or np.any(b_only):
        yy, xx = np.indices((h, w))
        if np.any(a_only):
            stripe_a = a_only & (((yy + xx) % 8) == 0)
            out[stripe_a] = (230, 245, 255)
        if np.any(b_only):
            stripe_b = b_only & (((yy - xx) % 8) == 0)
            out[stripe_b] = (255, 245, 225)

    return np.ascontiguousarray(out)


def render_confidence_map(
    rgb: np.ndarray,
    confidence: np.ndarray,
    opacity: float = 0.60,
) -> np.ndarray:
    """Render a colorblind-safe Viridis confidence heatmap blended over the RGB image."""
    src = _validate_rgb(rgb)
    h, w = src.shape[:2]
    conf = np.asarray(confidence, dtype=np.float32)
    if conf.ndim != 2:
        raise ValueError(f"Expected 2D confidence map, got shape {conf.shape}")
    if conf.shape != (h, w):
        conf = cv2.resize(
            np.ascontiguousarray(conf), (w, h), interpolation=cv2.INTER_LINEAR
        )
    conf_u8 = np.clip(np.rint(np.clip(conf, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(conf_u8, cv2.COLORMAP_VIRIDIS)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha = float(np.clip(opacity, 0.0, 1.0))
    blended = src.astype(np.float32) * (1.0 - alpha) + heat_rgb * alpha
    return np.ascontiguousarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def resolve_default_unet_model(explicit_path: str | Path | None = None) -> Path | None:
    """Return an explicit ONNX path or the first existing default Phase 4 model path."""
    if explicit_path is not None:
        return Path(explicit_path)
    for candidate in DEFAULT_UNET_MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def analyze_with_masks(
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
) -> tuple[AnalysisResult, MaskTriplet]:
    """Run existing core functions and return both AnalysisResult and work/leaf/lesion masks."""
    src = _validate_rgb(rgb)
    src_h, src_w = src.shape[:2]
    orig_w = image_w if image_w is not None else src_w
    orig_h = image_h if image_h is not None else src_h

    tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
    t_resize0 = time.perf_counter()
    work_rgb = (
        resize_area_int(src, tw, th)
        if (tw, th) != (src_w, src_h)
        else np.ascontiguousarray(src)
    )
    resize_ms = (time.perf_counter() - t_resize0) * 1000.0

    t0 = time.perf_counter()
    lab = rgb_to_lab(work_rgb)
    leaf_seg = segment_leaf(work_rgb, lab, method=leaf_method)
    lesion = detect_lesions(lab, leaf_seg.mask, profile)
    quant = quantify_masks(leaf_seg.mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
    qc_flags = compute_qc_flags(work_rgb, lab, leaf_seg, lesion, quant, profile)
    analyze_ms = (time.perf_counter() - t0) * 1000.0

    result = AnalysisResult(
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
    return result, (
        np.ascontiguousarray(work_rgb),
        np.asarray(leaf_seg.mask, dtype=bool),
        np.asarray(lesion.mask_mid, dtype=bool),
    )


def build_engine_runner(
    engine_name: str,
    profile: RuleProfile,
    *,
    model_path: str | Path | None = None,
    unet_runner: object | None = None,
) -> EngineRunner:
    """Return an engine runner callable for python_rule or Phase 4 python_unet."""
    if engine_name == "python_rule":

        def _run_rule(rgb: np.ndarray, **kwargs: object) -> tuple[AnalysisResult, MaskTriplet]:
            return analyze_with_masks(rgb, profile, **kwargs)  # type: ignore[arg-type]

        return _run_rule

    if engine_name == "python_unet":
        active_runner = unet_runner
        if active_runner is None:
            resolved = resolve_default_unet_model(model_path)
            if resolved is None or not resolved.is_file():
                target_hint = str(resolved) if resolved is not None else str(
                    DEFAULT_UNET_MODEL_CANDIDATES[0]
                )
                raise FileNotFoundError(
                    "U-Net ONNX 모델 파일을 찾을 수 없습니다 "
                    f"(Phase 4 학습 후 .onnx 선택 필요, 기본 경로: {target_hint})."
                )
            from leaftrace.unet.ort_runner import UnetOnnxRunner

            active_runner = UnetOnnxRunner(resolved, profile)

        def _run_unet(rgb: np.ndarray, **kwargs: object) -> tuple[AnalysisResult, MaskTriplet]:
            clean_kwargs = {k: v for k, v in kwargs.items() if k != "leaf_method"}
            return active_runner.analyze_with_masks(rgb, **clean_kwargs)  # type: ignore[attr-defined,return-value]

        return _run_unet

    raise ValueError(f"Unsupported engine '{engine_name}'.")


def run_ds11_self_check(profile: RuleProfile | None = None) -> DS11CheckSummary:
    """Execute the 55-case synthetic DS-11 golden self-check suite."""
    repo_root = Path(__file__).resolve().parents[3]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from tools.synth.ds11_golden import build_ds11_cases

    prof = profile if profile is not None else load_profile()
    cases = build_ds11_cases()
    t0 = time.perf_counter()

    passed = 0
    failures: list[str] = []
    category_counts: dict[str, int] = {}

    for case in cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
        res = analyze_rgb_array(
            case.rgb,
            prof,
            file_path=f"synth://{case.case_id}.png",
            sample_id=case.case_id,
            run_id="gui_ds11_self_check",
        )
        case_errs: list[str] = []
        if res.status != case.expected_status:
            case_errs.append(f"status={res.status} != {case.expected_status}")

        if res.status == "no_leaf":
            if res.ratio_pct is not None or res.grade is not None or res.lesion_count != 0:
                case_errs.append("no_leaf invariants violated")
        else:
            if res.leaf_px <= 0 or not (0 <= res.lesion_px <= res.leaf_px):
                case_errs.append("pixel count invariants violated")
            if (
                res.ratio_lo is None
                or res.ratio_pct is None
                or res.ratio_hi is None
                or not (res.ratio_lo <= res.ratio_pct <= res.ratio_hi)
            ):
                case_errs.append("ratio bounds invariant violated")
            if res.grade is None:
                case_errs.append("missing grade")

        if case.expected_grade is not None and res.grade != case.expected_grade:
            case_errs.append(f"grade={res.grade} != {case.expected_grade}")
        if case.min_lesion_count is not None and res.lesion_count < case.min_lesion_count:
            case_errs.append(f"count={res.lesion_count} < {case.min_lesion_count}")
        if case.max_lesion_count is not None and res.lesion_count > case.max_lesion_count:
            case_errs.append(f"count={res.lesion_count} > {case.max_lesion_count}")
        for flag in case.required_qc_flags:
            if flag not in res.qc_flags:
                case_errs.append(f"missing QC {flag}")
        if case.expected_work_size is not None and (res.work_w, res.work_h) != case.expected_work_size:
            case_errs.append(f"work_size={(res.work_w, res.work_h)} != {case.expected_work_size}")

        if case_errs:
            failures.append(f"{case.case_id}: {'; '.join(case_errs)}")
        else:
            passed += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DS11CheckSummary(
        total=len(cases),
        passed=passed,
        failed=len(failures),
        elapsed_ms=round(elapsed_ms, 2),
        failures=tuple(failures),
        category_counts=category_counts,
    )

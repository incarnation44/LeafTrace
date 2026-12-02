"""Immutable data structures and 32-column record serialization for LeafTrace core."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from leaftrace.constants import (
    COLS,
    DISCLAIMER_CODE,
    GRADE_EDGES,
    GRADE_LABELS,
    SCHEMA_VERSION,
)


def grade_from_ratio(ratio_pct: float | None) -> str | None:
    """Map continuous lesion area percentage to internal grade G0..G4, or None when unavailable."""
    if ratio_pct is None:
        return None
    for edge, label in zip(GRADE_EDGES, GRADE_LABELS[:-1], strict=True):
        if ratio_pct < edge:
            return label
    return GRADE_LABELS[-1]


@dataclass(frozen=True)
class LoadedImage:
    """Normalized 8-bit sRGB image and source metadata."""

    rgb: np.ndarray
    file_path: str
    file_sha256: str
    image_w: int
    image_h: int
    exif_orientation: int
    src_mode: str
    has_icc_profile: bool


@dataclass(frozen=True)
class RuleProfile:
    """Calibrated rule parameters loaded from JSON without touching val or test splits."""

    version: str
    params_hash: str
    healthy_mu_a: float
    healthy_mu_b: float
    healthy_cov_aa: float
    healthy_cov_ab: float
    healthy_cov_bb: float
    d2_ladder: tuple[float, ...]
    q_index: int
    morph_kernel: int
    gate_ratio_max: float
    gate_eta_min: float
    blur_laplacian_p01: float
    bg_lab_std_p99: float
    lesion_mode: str = "hue_hysteresis"
    hue_ladder: tuple[float, ...] = (15.0929, 17.7638, 20.4851, 27.4400, 34.1220)


@dataclass(frozen=True)
class LeafSegResult:
    """Leaf foreground mask and border-model diagnostics."""

    mask: np.ndarray
    method_used: str
    multi_leaf_count: int
    fallback_used: bool


@dataclass(frozen=True)
class LesionResult:
    """Three-tier nested lesion masks (lo <= mid <= hi <= leaf) and gate metadata."""

    mask_lo: np.ndarray
    mask_mid: np.ndarray
    mask_hi: np.ndarray
    specular_ratio: float
    otsu_eta: float
    gate_zeroed: bool


@dataclass(frozen=True)
class QuantifyResult:
    """Deterministic pixel counts, ratio sensitivity bounds, lesion count, and internal grade."""

    status: str
    leaf_px: int
    lesion_px: int
    ratio_pct: float | None
    ratio_lo: float | None
    ratio_hi: float | None
    lesion_count: int
    grade: str | None
    grade_ambig: bool


@dataclass(frozen=True)
class AnalysisResult:
    """End-to-end single-image analysis output conforming to the 32-column contract."""

    result_id: str
    run_id: str
    ts_utc: str
    file_path: str
    file_sha256: str
    sample_id: str
    leaf_id: str
    condition: str
    leaf_method: str
    lesion_method: str
    params_hash: str
    image_w: int
    image_h: int
    work_w: int
    work_h: int
    status: str
    error_code: str
    leaf_px: int
    lesion_px: int
    ratio_pct: float | None
    ratio_lo: float | None
    ratio_hi: float | None
    lesion_count: int
    grade: str | None
    qc_flags: tuple[str, ...]
    analyze_ms: float
    engine: str
    model_sha: str | None
    extra: dict[str, object]

    def to_record_dict(self) -> dict[str, object]:
        """Serialize into an ordered 32-column dictionary matching constants.COLS."""
        row: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "ts_utc": self.ts_utc,
            "file_path": self.file_path,
            "file_sha256": self.file_sha256,
            "sample_id": self.sample_id,
            "leaf_id": self.leaf_id,
            "condition": self.condition,
            "leaf_method": self.leaf_method,
            "lesion_method": self.lesion_method,
            "params_hash": self.params_hash,
            "image_w": self.image_w,
            "work_w": self.work_w,
            "status": self.status,
            "error_code": self.error_code,
            "leaf_px": self.leaf_px,
            "lesion_px": self.lesion_px,
            "ratio_pct": self.ratio_pct,
            "ratio_lo": self.ratio_lo,
            "ratio_hi": self.ratio_hi,
            "lesion_count": self.lesion_count,
            "grade": self.grade,
            "qc_flags": ",".join(self.qc_flags),
            "analyze_ms": round(self.analyze_ms, 3),
            "px_per_cm": None,
            "disclaimer_code": DISCLAIMER_CODE,
            "extra_json": json.dumps(self.extra, ensure_ascii=False, separators=(",", ":")),
            "image_h": self.image_h,
            "work_h": self.work_h,
            "engine": self.engine,
            "model_sha": self.model_sha,
        }
        return {col: row[col] for col in COLS}

"""Single source of truth (SSOT) constants for LeafTrace."""
from __future__ import annotations

SCHEMA_VERSION = 2
DISCLAIMER_CODE = "NON_DIAGNOSTIC_V1"
ODD_VERSION = "1.0"
SEED = 20261127

MIN_SHORT_SIDE_PX = 64
MAX_LONG_SIDE_PX = 8192
WORK_LONG_SIDE_PX = 1024
MIN_LEAF_AREA_RATIO = 0.01
MIN_LESION_PX_256 = 9

GRADE_EDGES = (1.0, 5.0, 15.0, 30.0)
GRADE_LABELS = ("G0", "G1", "G2", "G3", "G4")

ENGINES = ("python_rule", "python_unet", "wasm_rule", "wasm_unet")

QC_FLAGS = (
    "BLUR",
    "OVEREXP",
    "LOW_CHROMA",
    "SPECULAR",
    "MULTI_LEAF",
    "BG_NONUNIFORM",
    "LEAF_TOUCHES_BORDER",
    "GRADE_AMBIG",
    "GATE_ZEROED",
)

KPI: dict[str, float] = {
    "leaf_dice_min": 0.90,
    "lesion_dice_min": 0.60,
    "ratio_mae_max_pp": 5.0,
    "perturb_median_max_pp": 2.0,
    "perturb_p95_max_pp": 5.0,
    "healthy_fp_max": 0.05,
    "cpu256_p95_ms": 150.0,
    "cpu1024_p95_ms": 1000.0,
}

COLS: tuple[str, ...] = (
    "schema_version",
    "result_id",
    "run_id",
    "ts_utc",
    "file_path",
    "file_sha256",
    "sample_id",
    "leaf_id",
    "condition",
    "leaf_method",
    "lesion_method",
    "params_hash",
    "image_w",
    "work_w",
    "status",
    "error_code",
    "leaf_px",
    "lesion_px",
    "ratio_pct",
    "ratio_lo",
    "ratio_hi",
    "lesion_count",
    "grade",
    "qc_flags",
    "analyze_ms",
    "px_per_cm",
    "disclaimer_code",
    "extra_json",
    "image_h",
    "work_h",
    "engine",
    "model_sha",
)

if len(COLS) != 32:
    raise AssertionError(f"Expected 32 schema columns, got {len(COLS)}")

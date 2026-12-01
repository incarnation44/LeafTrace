"""Schema validation guards for 32-column LeafTrace analysis records."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import PureWindowsPath

from leaftrace.constants import COLS, DISCLAIMER_CODE, ENGINES, SCHEMA_VERSION

INT_COLS = {
    "schema_version",
    "image_w",
    "work_w",
    "leaf_px",
    "lesion_px",
    "lesion_count",
    "image_h",
    "work_h",
}
FLOAT_COLS = {"ratio_pct", "ratio_lo", "ratio_hi", "analyze_ms", "px_per_cm"}
NULLABLE_STR_COLS = {"grade", "model_sha"}


def validate_record(row: Mapping[str, object]) -> dict[str, object]:
    """Validate column completeness, non-diagnostic guards, and absolute-path prohibition."""
    missing = [col for col in COLS if col not in row]
    extra = [key for key in row if key not in COLS]
    if missing or extra:
        raise ValueError(f"Schema mismatch: missing={missing}, extra={extra}")

    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION}, got {row['schema_version']!r}")
    if row["disclaimer_code"] != DISCLAIMER_CODE:
        raise ValueError(
            f"Expected disclaimer_code={DISCLAIMER_CODE}, got {row['disclaimer_code']!r}"
        )
    if row["px_per_cm"] is not None:
        raise ValueError("px_per_cm must remain None without a calibrated reference scale")
    if row["engine"] not in ENGINES:
        raise ValueError(f"Invalid engine {row['engine']!r}; expected one of {ENGINES}")

    fp = str(row["file_path"])
    if PureWindowsPath(fp).is_absolute() or fp.startswith("/"):
        raise ValueError(f"Host absolute file_path is prohibited: {fp!r}")

    if row["status"] == "no_leaf":
        for field in ("ratio_pct", "ratio_lo", "ratio_hi", "grade"):
            if row[field] is not None:
                raise ValueError(f"{field} must be None when status == 'no_leaf'")

    return {col: row[col] for col in COLS}

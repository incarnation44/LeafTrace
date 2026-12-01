"""Unit and isolation tests for Phase 2 SSOT constants, int_area, and det_lab."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from skimage import color as skcolor

from leaftrace import constants
from leaftrace.core import cbrt4, resize_area_int, rgb_to_lab, work_size


def test_constants_ssot_contracts() -> None:
    """Verify 32-column schema, 9 QC flags, disclaimer, and grading bounds."""
    assert constants.SCHEMA_VERSION == 2
    assert constants.DISCLAIMER_CODE == "NON_DIAGNOSTIC_V1"
    assert len(constants.COLS) == 32
    assert len(set(constants.COLS)) == 32
    assert len(constants.QC_FLAGS) == 9
    assert len(constants.ENGINES) == 4
    assert constants.GRADE_EDGES == (1.0, 5.0, 15.0, 30.0)


def test_work_size_boundaries() -> None:
    """Verify work_size preserves <=1024px images and rounds oversized dimensions deterministically."""
    assert work_size(1023, 800) == (1023, 800)
    assert work_size(1024, 768) == (1024, 768)
    assert work_size(1025, 1025) == (1024, 1024)
    assert work_size(3024, 4032) == (768, 1024)
    with pytest.raises(ValueError):
        work_size(0, 100)


def test_resize_area_int_properties_and_errors() -> None:
    """Verify identity, constant-color preservation, odd dimensions, determinism, and validation."""
    solid = np.full((37, 53, 3), 173, dtype=np.uint8)
    assert np.array_equal(resize_area_int(solid, 53, 37), solid)
    down = resize_area_int(solid, 19, 13)
    assert down.shape == (13, 19, 3)
    assert down.dtype == np.uint8
    assert np.all(down == 173)

    rng = np.random.default_rng(constants.SEED)
    noisy = rng.integers(0, 256, size=(65, 97, 3), dtype=np.uint8)
    out1 = resize_area_int(noisy, 31, 23)
    out2 = resize_area_int(noisy, 31, 23)
    assert out1.shape == (23, 31, 3)
    assert np.array_equal(out1, out2)

    with pytest.raises(ValueError):
        resize_area_int(noisy, 98, 65)
    with pytest.raises(ValueError):
        resize_area_int(noisy.astype(np.float32), 31, 23)


def test_det_lab_precision_and_hex_lut() -> None:
    """Verify hex LUT integrity, cbrt4 accuracy, non-contiguous slices, and <=0.01 Lab match."""
    repo_root = Path(__file__).resolve().parents[1]
    lut_data = json.loads((repo_root / "profiles" / "lab_tables.json").read_text(encoding="utf-8"))
    assert len(lut_data["srgb_to_linear_hex"]) == 256

    probe = np.array([1e-6, 0.008856, 0.25, 0.5, 1.0, 2.0], dtype=np.float64)
    assert np.max(np.abs(cbrt4(probe) - np.cbrt(probe))) <= 1e-14
    with pytest.raises(ValueError):
        cbrt4(np.array([0.0], dtype=np.float64))

    axis = np.round(np.linspace(0, 255, 16)).astype(np.uint8)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1)
    max_diff = float(np.abs(rgb_to_lab(grid) - skcolor.rgb2lab(grid)).max())
    assert max_diff <= 0.01

    strided = grid[::2, ::2, ::2]
    assert np.allclose(rgb_to_lab(strided), skcolor.rgb2lab(strided), atol=0.01)


def test_core_import_isolation() -> None:
    """Verify leaftrace.core imports no GUI, ONNX, or SQLite modules."""
    code = (
        "import sys, leaftrace.constants, leaftrace.core.int_area, leaftrace.core.det_lab; "
        "forbidden = [m for m in ('PySide6', 'onnxruntime', 'sqlite3', 'cv2', 'PIL') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden modules imported: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

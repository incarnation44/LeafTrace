"""결정적 Lab(D65, f64). 사칙연산과 비트 시작값만 사용, libm cbrt/pow 미사용."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

XN = 0.95047
YN = 1.0
ZN = 1.08883
EPS = 216.0 / 24389.0
KAPPA = 24389.0 / 27.0
B1 = np.int64(715094163) << np.int64(32)  # fdlibm 세제곱근 시작 상수


def _load_srgb_lut() -> np.ndarray:
    """Load IEEE-754 hex sRGB linearization table shared across runtimes."""
    candidates = [
        Path(__file__).resolve().parents[3] / "profiles" / "lab_tables.json",
        Path.cwd() / "profiles" / "lab_tables.json",
    ]
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            hex_vals = data["srgb_to_linear_hex"]
            if len(hex_vals) != 256:
                raise ValueError(f"Expected 256 LUT entries in {path}, got {len(hex_vals)}")
            return np.array([float.fromhex(h) for h in hex_vals], dtype=np.float64)
    raise FileNotFoundError("Could not locate profiles/lab_tables.json")


LUT = _load_srgb_lut()


def cbrt4(x: np.ndarray) -> np.ndarray:
    """Compute positive cube roots via fdlibm bit seed and 4 Newton iterations."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if np.any(arr <= 0.0):
        raise ValueError("cbrt4 requires strictly positive finite inputs")
    y = (arr.view(np.int64) // 3 + B1).view(np.float64)
    for _ in range(4):
        y = (y + y + arr / (y * y)) / 3.0
    return y


def _lab_f(t: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(t, dtype=np.float64)
    out = (KAPPA * arr + 16.0) / 116.0
    mask = arr > EPS
    if np.any(mask):
        out[mask] = cbrt4(arr[mask])
    return out


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) image to deterministic CIE Lab float64."""
    arr = np.asarray(rgb)
    if arr.ndim < 1 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError("rgb must have shape (..., 3) and dtype uint8")

    r = LUT[arr[..., 0]]
    g = LUT[arr[..., 1]]
    b = LUT[arr[..., 2]]

    x = ((0.4124564 * r + 0.3575761 * g) + 0.1804375 * b) / XN
    y = ((0.2126729 * r + 0.7151522 * g) + 0.0721750 * b) / YN
    z = ((0.0193339 * r + 0.1191920 * g) + 0.9503041 * b) / ZN

    fx, fy, fz = _lab_f(x), _lab_f(y), _lab_f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)

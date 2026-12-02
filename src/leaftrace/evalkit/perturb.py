"""Linear-light sRGB conversion and 15 deterministic image perturbations (C-9 spec)."""
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from leaftrace.constants import SEED

PERTURBATION_NAMES: tuple[str, ...] = (
    "ev_-0.7",
    "ev_-0.35",
    "ev_+0.35",
    "ev_+0.7",
    "wb_warm",
    "wb_cool",
    "wb_magenta",
    "wb_green",
    "gamma_0.8",
    "gamma_1.25",
    "blur_0.8",
    "blur_1.5",
    "noise_s6",
    "jpeg_q70",
    "rot_5deg",
)

_EXPOSURE_EV: dict[str, float] = {
    "ev_-0.7": -0.7,
    "ev_-0.35": -0.35,
    "ev_+0.35": 0.35,
    "ev_+0.7": 0.7,
}

_WB_GAINS: dict[str, tuple[float, float, float]] = {
    "wb_warm": (1.12, 1.00, 0.88),
    "wb_cool": (0.88, 1.00, 1.12),
    "wb_magenta": (1.06, 0.92, 1.06),
    "wb_green": (0.94, 1.08, 0.94),
}

_GAMMA_VALUES: dict[str, float] = {
    "gamma_0.8": 0.8,
    "gamma_1.25": 1.25,
}

_BLUR_SIGMAS: dict[str, float] = {
    "blur_0.8": 0.8,
    "blur_1.5": 1.5,
}


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB image to float64 linear RGB in [0, 1]."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 sRGB input, got dtype {arr.dtype}")
    c = arr.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Convert float64 linear RGB in [0, 1] back to uint8 sRGB."""
    c = np.clip(np.asarray(linear_rgb, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_perturbation(rgb: np.ndarray, name: str, seed: int = SEED) -> np.ndarray:
    """Apply one of the 15 deterministic perturbations to a uint8 (H, W, 3) RGB image."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"rgb must have shape (H, W, 3) and dtype uint8, got {arr.shape} {arr.dtype}")

    if name in _EXPOSURE_EV:
        scale = 2.0 ** _EXPOSURE_EV[name]
        return linear_to_srgb(srgb_to_linear(arr) * scale)

    if name in _WB_GAINS:
        gains = np.array(_WB_GAINS[name], dtype=np.float64).reshape((1, 1, 3))
        return linear_to_srgb(srgb_to_linear(arr) * gains)

    if name in _GAMMA_VALUES:
        gamma = _GAMMA_VALUES[name]
        lin = np.clip(srgb_to_linear(arr), 0.0, 1.0)
        return linear_to_srgb(lin ** gamma)

    if name in _BLUR_SIGMAS:
        sigma = _BLUR_SIGMAS[name]
        lin = srgb_to_linear(arr)
        blurred = cv2.GaussianBlur(
            lin,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
        return linear_to_srgb(blurred)

    if name == "noise_s6":
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 6.0, size=arr.shape)
        noisy = np.clip(np.rint(arr.astype(np.float64) + noise), 0.0, 255.0)
        return noisy.astype(np.uint8)

    if name == "jpeg_q70":
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=70)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.asarray(decoded.convert("RGB"), dtype=np.uint8)

    if name == "rot_5deg":
        h, w = arr.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
        rotated = cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated.astype(np.uint8)

    raise ValueError(f"Unknown perturbation '{name}'. Expected one of {PERTURBATION_NAMES}")

"""Safe image loading, EXIF normalization, and sRGB 8-bit conversion."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageOps, UnidentifiedImageError

from leaftrace.constants import MAX_LONG_SIDE_PX, MIN_SHORT_SIDE_PX
from leaftrace.core.types import LoadedImage

_DECODE_ERRORS = (OSError, ValueError, SyntaxError, UnidentifiedImageError)


def sanitize_display_path(raw_path: str) -> str:
    """Strip host-absolute directories so recorded file_path never exposes local absolute paths."""
    p = PureWindowsPath(raw_path)
    if p.is_absolute() or raw_path.startswith("/"):
        return p.name or "image"
    return raw_path


def decode_bytes_srgb(raw: bytes, display_path: str) -> LoadedImage:
    """Decode raw image bytes, apply EXIF orientation, enforce bounds, and convert to sRGB uint8."""
    sha256 = hashlib.sha256(raw).hexdigest()
    safe_path = sanitize_display_path(display_path)
    try:
        with Image.open(BytesIO(raw)) as img:
            src_mode = img.mode
            exif = img.getexif()
            orientation = int(exif.get(274, 1)) if exif else 1
            has_icc = "icc_profile" in img.info
            oriented = ImageOps.exif_transpose(img)
            oriented.load()
            rgb_img = oriented.convert("RGB")
    except _DECODE_ERRORS as exc:
        raise ValueError(f"ERR_DECODE_FAILED:{type(exc).__name__}") from exc

    import numpy as np

    rgb = np.asarray(rgb_img, dtype=np.uint8)
    height, width = rgb.shape[:2]
    if min(width, height) < MIN_SHORT_SIDE_PX:
        raise ValueError("ERR_IMAGE_TOO_SMALL")
    if max(width, height) > MAX_LONG_SIDE_PX:
        raise ValueError("ERR_IMAGE_TOO_LARGE")

    return LoadedImage(
        rgb=rgb,
        file_path=safe_path,
        file_sha256=sha256,
        image_w=width,
        image_h=height,
        exif_orientation=orientation,
        src_mode=src_mode,
        has_icc_profile=has_icc,
    )


def load_image_srgb(path: str | Path, rel_display_path: str | None = None) -> LoadedImage:
    """Read an image file (including Unicode paths on Windows) and decode to sRGB uint8."""
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"ERR_FILE_READ:{type(exc).__name__}") from exc
    display = rel_display_path if rel_display_path is not None else file_path.name
    return decode_bytes_srgb(raw, display)

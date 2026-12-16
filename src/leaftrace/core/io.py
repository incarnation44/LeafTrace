"""Safe image loading, EXIF normalization, and sRGB 8-bit conversion."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from leaftrace.constants import MAX_LONG_SIDE_PX, MIN_SHORT_SIDE_PX
from leaftrace.core.types import LoadedImage
from leaftrace.paths import assert_safe_path

if TYPE_CHECKING:
    import numpy as np

_DECODE_ERRORS = (OSError, ValueError, SyntaxError, UnidentifiedImageError)

# Relative tolerance for "same aspect ratio": covers one-pixel rounding when a mask
# was exported at a different scale, but rejects any real crop or stretch.
ASPECT_RTOL = 0.01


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
            raw_w, raw_h = img.size
            if min(raw_w, raw_h) < MIN_SHORT_SIDE_PX:
                raise ValueError("ERR_IMAGE_TOO_SMALL")
            if max(raw_w, raw_h) > MAX_LONG_SIDE_PX:
                raise ValueError("ERR_IMAGE_TOO_LARGE")
            src_mode = img.mode
            exif = img.getexif()
            orientation = int(exif.get(274, 1)) if exif else 1
            has_icc = "icc_profile" in img.info
            oriented = ImageOps.exif_transpose(img)
            oriented.load()
            rgb_img = oriented.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("ERR_IMAGE_TOO_LARGE") from exc
    except _DECODE_ERRORS as exc:
        if str(exc) in ("ERR_IMAGE_TOO_SMALL", "ERR_IMAGE_TOO_LARGE"):
            raise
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
    assert_safe_path(path)
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"ERR_FILE_READ:{type(exc).__name__}") from exc
    display = rel_display_path if rel_display_path is not None else file_path.name
    return decode_bytes_srgb(raw, display)


def load_oriented_array(path: str | Path, *, mode: Literal["RGB", "L"]) -> np.ndarray:
    """Read an image or mask file, apply EXIF orientation, and return a uint8 array.

    This is the one loader shared by training-package builds and evaluation so that
    images and masks are oriented exactly like inference (``decode_bytes_srgb``).

    * ``mode="RGB"``: any source mode is converted to (H, W, 3) sRGB uint8.
    * ``mode="L"``: the file must already be 8-bit grayscale; it is never
      colour-converted (label values must survive bit for bit). Returns (H, W).
    """
    import numpy as np

    file_path = Path(path)
    with Image.open(file_path) as img:
        if mode == "L" and img.mode != "L":
            raise ValueError(
                f"Expected 8-bit grayscale ('L') mask, got mode '{img.mode}' in {file_path}"
            )
        oriented = ImageOps.exif_transpose(img)
        oriented.load()
        if mode == "RGB":
            oriented = oriented.convert("RGB")
        return np.array(oriented, dtype=np.uint8)


def check_same_aspect(
    image_hw: tuple[int, ...], mask_hw: tuple[int, ...], *, what: str
) -> None:
    """Raise ValueError when an image and its mask do not share an aspect ratio.

    Resizing a pair with different aspect ratios would silently stretch one onto
    the other, so the caller must fix the files instead.
    """
    ih, iw = int(image_hw[0]), int(image_hw[1])
    mh, mw = int(mask_hw[0]), int(mask_hw[1])
    if min(ih, iw, mh, mw) <= 0:
        raise ValueError(f"ERR_EMPTY_IMAGE: {what} image {iw}x{ih}, mask {mw}x{mh}")
    image_ratio = iw / ih
    mask_ratio = mw / mh
    if abs(image_ratio - mask_ratio) > ASPECT_RTOL * image_ratio:
        raise ValueError(
            f"ERR_ASPECT_MISMATCH: {what} image {iw}x{ih} vs mask {mw}x{mh}"
        )

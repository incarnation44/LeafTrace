"""One letterbox rule for the DS-18 package, the Kaggle trainer and ONNX inference."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from leaftrace.core.int_area import resize_area_int
from leaftrace.core.letterbox import (
    LetterboxBox,
    border_fill,
    crop_box,
    letterbox_box,
    letterbox_mask,
    letterbox_rgb,
)
from leaftrace.unet import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    decode_unet_masks,
    preprocess_unet_rgb,
    upsample_probs,
)
from tools.phase4.build_ds18_package import _fit_mask, _fit_rgb, _pad_to_square

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "tools" / "phase4" / "train_unet_kaggle.py"
BACKDROP = (231, 224, 210)
LEAF = (52, 132, 58)


def _trainer():
    name = "train_unet_kaggle_letterbox_test"
    spec = importlib.util.spec_from_file_location(name, TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _wide_photo(height: int = 300, width: int = 400) -> np.ndarray:
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[...] = BACKDROP
    rgb[60:240, 100:300] = LEAF
    return rgb


def test_letterbox_box_geometry() -> None:
    assert letterbox_box(300, 400, 256, 256) == LetterboxBox(400, 400, 50, 0, 300, 400)
    assert letterbox_box(401, 300, 256, 256) == LetterboxBox(401, 401, 0, 50, 401, 300)
    assert letterbox_box(256, 256, 256, 256).is_identity
    # Non-square target (dynamic-HW export): 300x300 into 384x512 pads left/right.
    assert letterbox_box(300, 300, 384, 512) == LetterboxBox(300, 400, 0, 50, 300, 300)
    with pytest.raises(ValueError):
        letterbox_box(0, 10, 256, 256)


def test_border_fill_is_lower_median_of_ring() -> None:
    rgb = _wide_photo()
    assert border_fill(rgb) == BACKDROP
    ring = np.array([[1], [2], [3], [4]], dtype=np.uint8).reshape(2, 2, 1)
    assert border_fill(ring) == (2,)  # lower median of 4 values, no rounding rule


def test_rgb_and_mask_letterbox_line_up() -> None:
    rgb = _wide_photo()
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[60:240, 100:300] = 1
    padded, box = letterbox_rgb(rgb, 256, 256)
    padded_mask, mask_box = letterbox_mask(mask, 256, 256)
    assert box == mask_box
    assert padded.shape == (400, 400, 3)
    np.testing.assert_array_equal(padded[0, 0], BACKDROP)
    np.testing.assert_array_equal(padded_mask == 1, (padded == LEAF).all(axis=-1))
    np.testing.assert_array_equal(crop_box(padded, box), rgb)


def test_square_inference_input_is_unchanged() -> None:
    """Square photos keep exactly the old preprocessing (resize_area_int + normalize)."""
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    x = resize_area_int(rgb, 256, 256).astype(np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    expected = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None], dtype=np.float32)
    np.testing.assert_array_equal(preprocess_unet_rgb(rgb), expected)


def test_inference_pads_like_the_training_package() -> None:
    rgb = _wide_photo()
    tensor = preprocess_unet_rgb(rgb, size=256)
    package_rgb = _fit_rgb(rgb)  # what build_ds18_package writes for the same photo
    x = package_rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    np.testing.assert_array_equal(tensor[0], np.transpose(x, (2, 0, 1)))


def test_decode_undoes_the_padding() -> None:
    # Model output at 256x256 that marks exactly the letterboxed leaf as class 1.
    rgb = _wide_photo()
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[60:240, 100:300] = 1
    model_mask = _fit_mask(mask)
    probs = np.zeros((3, 256, 256), dtype=np.float32)
    probs[0] = model_mask == 0
    probs[1] = model_mask == 1
    leaf, *_ = decode_unet_masks(probs, 300, 400)
    assert leaf.shape == (300, 400)
    agreement = float(np.mean(leaf == (mask == 1)))
    assert agreement > 0.99
    # Stretching instead would shift the leaf vertically; padding keeps rows 60..239.
    rows = np.flatnonzero(leaf.any(axis=1))
    assert abs(int(rows[0]) - 60) <= 2 and abs(int(rows[-1]) - 239) <= 2


def test_upsample_probs_square_path_is_plain_resize() -> None:
    import cv2

    from leaftrace.unet.ort_runner import resize_bilinear_f32_crop

    probs = np.random.default_rng(3).random((3, 256, 256), dtype=np.float32)
    up = upsample_probs(probs, 512, 512)
    for cls in range(3):
        # No padding: the crop is the whole canvas.
        np.testing.assert_array_equal(
            up[cls], resize_bilinear_f32_crop(probs[cls], 512, 512, 0, 0, 512, 512)
        )
        # Same bilinear sampling as cv2 INTER_LINEAR; only float32 rounding order differs
        # (cv2 goes through Intel IPP, whose bits depend on the CPU dispatch level).
        ref = cv2.resize(probs[cls], (512, 512), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_allclose(up[cls], ref, rtol=0, atol=5e-7)


def test_upsample_probs_does_not_depend_on_opencv_ipp() -> None:
    import cv2

    probs = np.random.default_rng(4).random((3, 256, 256), dtype=np.float32)
    was = cv2.ipp.useIPP()
    try:
        cv2.ipp.setUseIPP(True)
        a = upsample_probs(probs, 768, 1024)
        cv2.ipp.setUseIPP(False)
        b = upsample_probs(probs, 768, 1024)
    finally:
        cv2.ipp.setUseIPP(was)
    np.testing.assert_array_equal(a, b)


def test_upsample_probs_matches_hand_computed_taps() -> None:
    # 2 -> 4 upsample: cv2 INTER_LINEAR positions -0.25, 0.25, 0.75, 1.25 (edges clamped).
    src = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    up = upsample_probs(np.stack([src, src, src]), 4, 4)[0]
    row0 = [0.0, 0.25, 0.75, 1.0]
    expect = np.array([[v + 2.0 * w for v in row0] for w in (0.0, 0.25, 0.75, 1.0)], dtype=np.float32)
    np.testing.assert_array_equal(up, expect)


def test_package_builder_uses_the_shared_letterbox() -> None:
    rgb = _wide_photo()
    padded, _ = letterbox_rgb(rgb, 256, 256)
    np.testing.assert_array_equal(_pad_to_square(rgb, border_fill(rgb)), padded)


def test_trainer_copy_matches_shared_letterbox() -> None:
    module = _trainer()
    for shape, target in [((300, 400), (256, 256)), ((401, 300), (1, 1)), ((300, 300), (384, 512))]:
        box = letterbox_box(*shape, *target)
        assert module.letterbox_box(*shape, *target) == (box.pad_h, box.pad_w, box.top, box.left)
    rgb = _wide_photo()
    assert module.border_fill(rgb) == border_fill(rgb)
    np.testing.assert_array_equal(module.letterbox_square(rgb), letterbox_rgb(rgb, 1, 1)[0])
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[60:240, 100:300] = 2
    np.testing.assert_array_equal(
        module.letterbox_square(mask, fill=0), letterbox_mask(mask, 1, 1)[0]
    )
    # The trainer's resized label lines up with the package mask for the same photo.
    np.testing.assert_array_equal(module.resize_mask(mask, 256), _fit_mask(mask))
    # Square training images (the whole DS-18 package) are untouched by the letterbox.
    square = np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    np.testing.assert_array_equal(module.letterbox_square(square), square)


def test_border_fill_edge_cases_and_validation() -> None:
    """Thin/1x1/3x3 rings exclude interior pixels, avoid corner double-counting, reject empty."""
    # 1x1 and 1xN / Nx1
    assert border_fill(np.array([[[10, 20, 30]]], dtype=np.uint8)) == (10, 20, 30)
    row = np.array([10, 50, 20, 40, 30], dtype=np.uint8).reshape(1, 5, 1)
    assert border_fill(row) == (30,)
    assert border_fill(row.transpose(1, 0, 2)) == (30,)

    # 3x3: interior value (255) must not affect the 8-pixel outer ring lower median (index 3).
    ring3 = np.array(
        [[1, 2, 3], [8, 255, 4], [7, 6, 5]],
        dtype=np.uint8,
    )
    assert border_fill(ring3) == (4,)

    # Empty and bad-rank arrays raise ValueError.
    with pytest.raises(ValueError, match="non-empty"):
        border_fill(np.zeros((0, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="non-empty"):
        border_fill(np.zeros((4, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="2D or 3D"):
        border_fill(np.zeros((1, 4, 4, 3), dtype=np.uint8))


def test_letterbox_and_upsample_extreme_nonsquare_and_solid() -> None:
    """Extreme aspect ratios, non-square targets, small upscales, and solid colours stay exact."""
    solid_color = (17, 142, 233)
    cases = [
        ((1, 1), (256, 256)),
        ((2, 100), (256, 256)),
        ((100, 2), (256, 256)),
        ((64, 1024), (256, 256)),
        ((1024, 64), (256, 256)),
        ((100, 150), (256, 256)),  # smaller than model input (upscale path)
        ((300, 300), (384, 512)),  # non-square model input
        ((100, 511), (384, 512)),  # pad_h == out_h while pad_w < out_w
        ((401, 300), (256, 256)),  # tall odd-pixel padding
    ]
    for (h, w), (oh, ow) in cases:
        solid = np.full((h, w, 3), solid_color, dtype=np.uint8)
        tensor = preprocess_unet_rgb(solid, size=(oh, ow))
        assert tensor.shape == (1, 3, oh, ow)
        assert tensor.dtype == np.float32
        for c in range(3):
            expected = np.float32((solid_color[c] / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c])
            np.testing.assert_allclose(tensor[0, c], expected, atol=1e-6)

        probs = np.zeros((3, oh, ow), dtype=np.float32)
        probs[1] = 0.75
        probs[2] = 0.25
        up = upsample_probs(probs, h, w)
        assert up.shape == (3, h, w)
        np.testing.assert_allclose(up[1], 0.75, atol=1e-5)
        leaf, lo, mid, hi, _ = decode_unet_masks(probs, h, w)
        assert leaf.shape == (h, w) and leaf.all()
        assert not lo.any() and not mid.any() and not hi.any()

    # Tall odd-pixel roundtrip (401x300 -> 256x256 -> 401x300) preserves leaf column bounds.
    tall_mask = np.zeros((401, 300), dtype=np.uint8)
    tall_mask[80:320, 60:240] = 1
    model_mask = _fit_mask(tall_mask)
    probs = np.zeros((3, 256, 256), dtype=np.float32)
    probs[0] = model_mask == 0
    probs[1] = model_mask == 1
    leaf, *_ = decode_unet_masks(probs, 401, 300)
    assert leaf.shape == (401, 300)
    assert float(np.mean(leaf == (tall_mask == 1))) > 0.99
    cols = np.flatnonzero(leaf.any(axis=0))
    assert abs(int(cols[0]) - 60) <= 2 and abs(int(cols[-1]) - 239) <= 2

    # upsample_probs validates rank and positive dimensions even when (in_h, in_w) == (out_h, out_w).
    with pytest.raises(ValueError, match="probabilities"):
        upsample_probs(np.zeros((1, 3, 16, 16), dtype=np.float32), 16, 16)
    with pytest.raises(ValueError, match="positive"):
        upsample_probs(np.zeros((3, 0, 0), dtype=np.float32), 0, 0)

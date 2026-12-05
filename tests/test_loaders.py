"""Shared image/mask loader: EXIF orientation, aspect checks, and DS-16 size handling."""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from leaftrace.core.io import check_same_aspect, load_image_srgb, load_oriented_array
from leaftrace.evalkit import load_manual_mask_012
from tools.phase4.build_ds18_package import Blacklist, _fit_mask, _fit_rgb, _load_ds16

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "tools" / "phase4" / "train_unet_kaggle.py"
ORIENTATION_TAG = 274
ROTATE_90_CW = 6  # stored pixels must be rotated 90 degrees clockwise for display


def _trainer():
    name = "train_unet_kaggle_loader_test"
    spec = importlib.util.spec_from_file_location(name, TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _save(path: Path, arr: np.ndarray, *, orientation: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8))
    if orientation is None:
        img.save(path, format="PNG")
    else:
        exif = Image.Exif()
        exif[ORIENTATION_TAG] = orientation
        img.save(path, format="PNG", exif=exif.tobytes())
    return path


def _stored_rgb(height: int = 40, width: int = 64) -> np.ndarray:
    """Non-symmetric RGB pattern so any rotation or flip is detectable."""
    yy, xx = np.mgrid[0:height, 0:width]
    return np.stack([xx * 3, yy * 5, (xx + 2 * yy) % 256], axis=-1).astype(np.uint8)


def _stored_mask(height: int = 40, width: int = 64) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[5:35, 4:60] = 128
    mask[8:14, 6:20] = 255  # lesion near the top-left corner, touching healthy leaf
    return mask


# ---------------------------------------------------------------------------
# core.io shared loader
# ---------------------------------------------------------------------------


def test_shared_rgb_loader_applies_exif_like_inference(tmp_path: Path) -> None:
    stored = _stored_rgb(320, 512)  # above the inference minimum short side
    path = _save(tmp_path / "rot.png", stored, orientation=ROTATE_90_CW)
    rgb = load_oriented_array(path, mode="RGB")
    assert rgb.shape == (512, 320, 3)
    np.testing.assert_array_equal(rgb, np.rot90(stored, k=-1))
    # Same pixels as the inference decoder (core/io.decode_bytes_srgb).
    np.testing.assert_array_equal(rgb, load_image_srgb(path).rgb)


def test_shared_mask_loader_applies_exif_and_keeps_values(tmp_path: Path) -> None:
    stored = _stored_mask()
    path = _save(tmp_path / "rot_mask.png", stored, orientation=ROTATE_90_CW)
    raw = load_oriented_array(path, mode="L")
    np.testing.assert_array_equal(raw, np.rot90(stored, k=-1))
    assert set(np.unique(raw)) == {0, 128, 255}


def test_shared_mask_loader_rejects_colour_masks(tmp_path: Path) -> None:
    path = _save(tmp_path / "rgb_mask.png", _stored_rgb())
    with pytest.raises(ValueError, match="grayscale"):
        load_oriented_array(path, mode="L")


def test_manual_mask_loader_applies_exif(tmp_path: Path) -> None:
    stored = _stored_mask()
    path = _save(tmp_path / "manual.png", stored, orientation=ROTATE_90_CW)
    mask = load_manual_mask_012(path)
    expected = np.rot90(stored, k=-1)
    assert mask.shape == expected.shape
    np.testing.assert_array_equal(mask == 2, expected == 255)
    np.testing.assert_array_equal(mask == 1, expected == 128)


def test_check_same_aspect() -> None:
    check_same_aspect((768, 1024, 3), (768, 1024), what="same")
    check_same_aspect((767, 1023, 3), (192, 256), what="rounded downscale")
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        check_same_aspect((768, 1024, 3), (1024, 768), what="rotated")
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        check_same_aspect((256, 256, 3), (256, 300), what="stretched")
    with pytest.raises(ValueError, match="ERR_EMPTY_IMAGE"):
        check_same_aspect((0, 10, 3), (10, 10), what="empty")


# ---------------------------------------------------------------------------
# DS-18 package builder
# ---------------------------------------------------------------------------


def _ds16_dir(
    tmp_path: Path,
    image: np.ndarray,
    mask: np.ndarray,
    *,
    image_exif: int | None = None,
    mask_exif: int | None = None,
) -> tuple[Path, list[dict[str, str]]]:
    ds16 = tmp_path / "ds16"
    _save(ds16 / "images" / "01.png", image, orientation=image_exif)
    _save(ds16 / "masks" / "01.png", mask, orientation=mask_exif)
    columns = ("index", "work_image", "expected_mask", "class", "relpath", "leaf_id",
               "sha256", "split")
    row = {
        "index": "01",
        "work_image": "01.png",
        "expected_mask": "01.png",
        "class": "Tomato___Early_blight",
        "relpath": "Tomato___Early_blight/a.jpg",
        "leaf_id": "leaf01",
        "sha256": "0" * 64,
        "split": "train",
    }
    with (ds16 / "mapping.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(columns))
        writer.writeheader()
        writer.writerow(row)
    split_rows = [{"relpath": row["relpath"], "split": "train", "group_id": "g01"}]
    return ds16, split_rows


def _square_pair(side: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:side, 0:side]
    centre = side / 2.0
    leaf = (yy - centre) ** 2 + (xx - centre) ** 2 <= (0.37 * side) ** 2
    lesion = (yy - 0.46 * side) ** 2 + (xx - 0.55 * side) ** 2 <= (0.05 * side) ** 2
    image = np.full((side, side, 3), 232, dtype=np.uint8)
    image[leaf] = (52, 132, 58)
    image[lesion & leaf] = (62, 44, 30)
    mask = np.where(leaf, 128, 0).astype(np.uint8)
    mask[lesion & leaf] = 255
    return image, mask


def test_ds16_large_photo_is_checked_before_resize(tmp_path: Path) -> None:
    image, mask = _square_pair(1024)
    ds16, split_rows = _ds16_dir(tmp_path, image, mask)
    (sample,) = _load_ds16(ds16, split_rows, Blacklist())
    assert sample.image.shape == (256, 256, 3)
    assert sample.mask.shape == (256, 256)
    assert set(np.unique(sample.mask)) == {0, 1, 2}


def test_ds16_mismatched_mask_size_still_fails(tmp_path: Path) -> None:
    image, _ = _square_pair(512)
    _, mask = _square_pair(256)
    ds16, split_rows = _ds16_dir(tmp_path, image, mask)
    with pytest.raises(AssertionError, match="shape"):
        _load_ds16(ds16, split_rows, Blacklist())


def test_ds16_aspect_mismatch_raises(tmp_path: Path) -> None:
    image, mask = _square_pair(512)
    ds16, split_rows = _ds16_dir(tmp_path, image[:, :384], mask)
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        _load_ds16(ds16, split_rows, Blacklist())


def test_ds16_exif_rotated_pair_loads_upright(tmp_path: Path) -> None:
    image, mask = _square_pair(256)
    # Store both rotated the other way, tagged so EXIF turns them back upright.
    ds16, split_rows = _ds16_dir(
        tmp_path,
        np.rot90(image, k=1),
        np.rot90(mask, k=1),
        image_exif=ROTATE_90_CW,
        mask_exif=ROTATE_90_CW,
    )
    (sample,) = _load_ds16(ds16, split_rows, Blacklist())
    np.testing.assert_array_equal(sample.image, image)
    np.testing.assert_array_equal(sample.mask == 2, mask == 255)


def test_fit_refuses_to_stretch_non_square_sources() -> None:
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        _fit_rgb(np.zeros((300, 400, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        _fit_mask(np.zeros((300, 400), dtype=np.uint8))
    assert _fit_rgb(np.zeros((512, 512, 3), dtype=np.uint8)).shape == (256, 256, 3)
    assert _fit_mask(np.zeros((512, 512), dtype=np.uint8)).shape == (256, 256)


# ---------------------------------------------------------------------------
# Standalone Kaggle trainer copy
# ---------------------------------------------------------------------------


def test_trainer_loaders_match_shared_loader(tmp_path: Path) -> None:
    module = _trainer()
    image_path = _save(tmp_path / "img.png", _stored_rgb(), orientation=ROTATE_90_CW)
    mask_path = _save(tmp_path / "mask.png", _stored_mask(), orientation=ROTATE_90_CW)
    np.testing.assert_array_equal(
        module.load_rgb(image_path), load_oriented_array(image_path, mode="RGB")
    )
    np.testing.assert_array_equal(module.load_mask_012(mask_path), load_manual_mask_012(mask_path))
    rgb, label = module.load_pair(image_path, mask_path)
    assert rgb.shape[:2] == label.shape == (64, 40)


def test_trainer_pair_aspect_mismatch_raises(tmp_path: Path) -> None:
    module = _trainer()
    image_path = _save(tmp_path / "img.png", _stored_rgb())
    # Only the mask is tagged as rotated, so the pair no longer lines up.
    mask_path = _save(tmp_path / "mask.png", _stored_mask(), orientation=ROTATE_90_CW)
    with pytest.raises(ValueError, match="ERR_ASPECT_MISMATCH"):
        module.load_pair(image_path, mask_path)


def test_trainer_aspect_rule_matches_shared_rule() -> None:
    module = _trainer()
    cases = [((768, 1024), (768, 1024)), ((767, 1023), (192, 256)), ((256, 256), (256, 300))]
    for image_hw, mask_hw in cases:
        shared_ok = trainer_ok = True
        try:
            check_same_aspect(image_hw, mask_hw, what="x")
        except ValueError:
            shared_ok = False
        try:
            module.check_same_aspect(image_hw, mask_hw, what="x")
        except ValueError:
            trainer_ok = False
        assert shared_ok == trainer_ok

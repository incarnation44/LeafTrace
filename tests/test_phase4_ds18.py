"""Synthetic-only tests for the Phase 4 DS-18 package builder."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from tools.phase4.build_ds18_package import (
    COLOR_PROFILE_B1,
    COLOR_PROFILE_V1,
    COLOR_PROFILES,
    MANIFEST_COLUMNS,
    Blacklist,
    BuildConfig,
    Ds16Sample,
    LesionPatch,
    _assert_safe_path,
    _chlorotic_halo_color,
    _collect_lesion_patches,
    _fill_mask_holes,
    _necrotic_color,
    _paint_lesions,
    _parse_args,
    _transplant_lesion,
    build_package,
    synthesize_sample,
)

SIZE = 256
SPLIT_COLUMNS = (
    "relpath",
    "seg_relpath",
    "class",
    "leaf_id",
    "group_id",
    "sha256",
    "seg_sha256",
    "split",
    "target_spot_fixed",
)
BAD_TOKENS = ("leaftrace_sealed", "test_manifest_pending_seal", "04_ds17_relabel")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _leaf_circle(ratio: float) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    radius = math.sqrt(max(ratio, 1e-6) * SIZE * SIZE / math.pi)
    return (yy - SIZE / 2.0) ** 2 + (xx - SIZE / 2.0) ** 2 <= radius**2


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(path, format="PNG")


def _healthy_pair() -> tuple[np.ndarray, np.ndarray]:
    leaf = _leaf_circle(0.35)
    rgb = np.full((SIZE, SIZE, 3), 236, dtype=np.uint8)
    rgb[leaf] = np.array([46, 128, 54], dtype=np.uint8)
    seg = rgb.copy()
    seg[~leaf] = 0
    return rgb, seg


def _full_pair() -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((SIZE, SIZE, 3), 120, dtype=np.uint8)
    rgb[0:8, 0:8] = 0
    return rgb, rgb.copy()


def _ds16_pair() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    leaf = (yy - SIZE / 2.0) ** 2 + (xx - SIZE / 2.0) ** 2 <= 95**2
    lesion = (yy - 118) ** 2 + (xx - 142) ** 2 <= 13**2
    image = np.full((SIZE, SIZE, 3), 232, dtype=np.uint8)
    image[leaf] = np.array([52, 132, 58], dtype=np.uint8)
    image[lesion & leaf] = np.array([62, 44, 30], dtype=np.uint8)
    mask = np.where(leaf, 128, 0).astype(np.uint8)
    mask[lesion & leaf] = 255
    return image, mask


def _row(
    relpath: str,
    cls: str,
    index: int,
    split: str,
    tag: str,
) -> dict[str, str]:
    return {
        "relpath": relpath,
        "seg_relpath": relpath,
        "class": cls,
        "leaf_id": f"{cls}:::{index}",
        "group_id": f"grp_{index:05d}",
        "sha256": _digest(f"{tag}:{relpath}"),
        "seg_sha256": _digest(f"{tag}:seg:{relpath}"),
        "split": split,
        "target_spot_fixed": "0",
    }


def _write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_inputs(root: Path) -> tuple[BuildConfig, dict[str, set[str]]]:
    pv_color = root / "pv" / "color"
    pv_seg = root / "pv" / "segmented"
    ds16 = root / "ds16"
    rows: list[dict[str, str]] = []
    healthy_rel = set()
    bad_rel = set()
    index = 0

    # Ten healthy PlantVillage-style leaves used as DS-18 base photographs.
    for offset in range(10):
        index += 1
        rel = f"Tomato___healthy/healthy_{offset:02d}.png"
        rgb, seg = _healthy_pair()
        _write_rgb(pv_color / rel, rgb)
        _write_rgb(pv_seg / rel, seg)
        rows.append(_row(rel, "Tomato___healthy", index, "train", "healthy"))
        healthy_rel.add(rel)

    # Two rows per class: four valid classes plus two out-of-range area classes.
    classes = [
        ("Tomato___Bacterial_spot", 0.42, False),
        ("Tomato___Early_blight", 0.55, False),
        ("Tomato___Late_blight", 0.31, False),
        ("Tomato___Septoria_leaf_spot", 0.65, False),
        ("Tomato___Target_Spot", 0.02, True),
        ("Tomato___Leaf_Mold", 0.0, True),
    ]
    for cls, ratio, full in classes:
        for offset in range(2):
            index += 1
            rel = f"{cls}/sample_{offset:02d}.png"
            rgb, seg = _full_pair() if full else _healthy_pair()
            if not full:
                leaf = _leaf_circle(ratio)
                segment = np.full((SIZE, SIZE, 3), 238, dtype=np.uint8)
                segment[leaf] = np.array([40, 120, 60], dtype=np.uint8)
                rgb = segment
                seg = segment.copy()
                seg[~leaf] = 0
            _write_rgb(pv_color / rel, rgb)
            _write_rgb(pv_seg / rel, seg)
            rows.append(_row(rel, cls, index, "train", "pv"))
            if full or ratio < 0.05:
                bad_rel.add(rel)

    # Five DS-16 manual labels, all declared as train rows upstream.
    ds16_rows = []
    for offset in range(5):
        index += 1
        cls = "Tomato___Early_blight" if offset < 4 else "Tomato___Target_Spot"
        rel = f"{cls}/ds16_{offset:02d}.png"
        image, mask = _ds16_pair()
        _write_rgb(ds16 / "images" / f"{offset + 1:02d}_sample.png", image)
        mask_path = ds16 / "masks" / f"{offset + 1:02d}_sample.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask, mode="L").save(mask_path, format="PNG")
        split_row = _row(rel, cls, index, "train", "ds16")
        rows.append(split_row)
        ds16_rows.append(
            {
                "index": f"{offset + 1:02d}",
                "work_image": f"{offset + 1:02d}_sample.png",
                "expected_mask": f"{offset + 1:02d}_sample.png",
                "class": cls,
                "relpath": rel,
                "leaf_id": split_row["leaf_id"],
                "sha256": split_row["sha256"],
                "split": "train",
            }
        )
    _write_csv(
        ds16 / "mapping.csv",
        ds16_rows,
        ("index", "work_image", "expected_mask", "class", "relpath", "leaf_id", "sha256", "split"),
    )

    # Three validation rows that must never reach the package.
    val_rows = []
    for offset in range(3):
        index += 1
        rel = f"Tomato___Bacterial_spot/val_{offset:02d}.png"
        val_row = _row(rel, "Tomato___Bacterial_spot", index, "val", "val")
        rows.append(val_row)
        val_rows.append(val_row)

    ds17_dir = root / "ds17_val"
    _write_csv(
        ds17_dir / "mapping.csv",
        [_row("Tomato___Late_blight/ds17_00.png", "Tomato___Late_blight", 9001, "val", "ds17")],
        SPLIT_COLUMNS,
    )

    split_csv = root / "split_v1_dev.csv"
    _write_csv(split_csv, rows, SPLIT_COLUMNS)

    cfg = BuildConfig(
        split_csv=split_csv,
        ds16_dir=ds16,
        ds17_val_dir=ds17_dir,
        pv_root=root / "pv",
        out_dir=root / "out",
        ds18_count=20,
        seg_train_count=1000,
        seg_devval_count=1000,
    )
    metadata = {
        "healthy": healthy_rel,
        "bad": bad_rel,
        "val": {row["relpath"] for row in val_rows},
        "ds16": {row["relpath"] for row in ds16_rows},
    }
    return cfg, metadata


@pytest.fixture(scope="module")
def mini_package(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("phase4")
    cfg, metadata = _make_inputs(root)
    report = build_package(cfg)
    package_dir = cfg.out_dir / "package" / "leaftrace-train"
    rows = list(csv.DictReader((package_dir / "manifest.csv").open(encoding="utf-8", newline="")))
    return cfg, report, metadata, package_dir, rows


def test_assert_safe_path_blocks_sealed_tokens(tmp_path: Path) -> None:
    for token in BAD_TOKENS:
        with pytest.raises(PermissionError):
            _assert_safe_path(Path("D:/work") / token / "sample.png")
        with pytest.raises(PermissionError):
            _assert_safe_path(Path("D:/work") / token.upper() / "sample.png")
    _assert_safe_path(tmp_path / "package" / "leaftrace-train.zip")


def test_build_refuses_test_rows(tmp_path: Path) -> None:
    cfg, _ = _make_inputs(tmp_path)
    with cfg.split_csv.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    rows[0]["split"] = "test"
    _write_csv(cfg.split_csv, rows, SPLIT_COLUMNS)
    with pytest.raises(AssertionError):
        build_package(cfg)


def test_build_refuses_sealed_output_dir(tmp_path: Path) -> None:
    cfg, _ = _make_inputs(tmp_path)
    sealed = BuildConfig(
        split_csv=cfg.split_csv,
        ds16_dir=cfg.ds16_dir,
        ds17_val_dir=cfg.ds17_val_dir,
        pv_root=cfg.pv_root,
        out_dir=tmp_path / "leaftrace_sealed" / "phase4",
        ds18_count=cfg.ds18_count,
        seg_train_count=cfg.seg_train_count,
        seg_devval_count=cfg.seg_devval_count,
    )
    with pytest.raises(PermissionError):
        build_package(sealed)


def test_manifest_contract(mini_package) -> None:
    _, report, _, package_dir, rows = mini_package
    header = next(csv.reader((package_dir / "manifest.csv").open(encoding="utf-8", newline="")))
    assert tuple(header) == MANIFEST_COLUMNS
    assert len(rows) == report["counts"]["total"]
    assert {row["split"] for row in rows} == {"train", "devval"}
    assert {row["full"] for row in rows} <= {"0", "1"}
    assert {row["source_type"] for row in rows} == {
        "ds16",
        "ds18_healthy",
        "ds18_diseased",
        "pv_seg_partial",
    }
    for row in rows:
        assert row["image"] == f"images/{Path(row['image']).stem}.png"
        assert row["mask"].startswith("masks/")
        assert not Path(row["image"]).is_absolute()
        assert (package_dir / row["image"]).is_file()
        assert (package_dir / row["mask"]).is_file()


def test_zip_layout_is_kaggle_ready(mini_package) -> None:
    cfg, _, _, _package_dir, rows = mini_package
    zip_path = cfg.out_dir / "package" / "leaftrace-train.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        assert "manifest.csv" in names
        assert sum(name.startswith("images/") for name in names) == len(rows)
        assert sum(name.startswith("masks/") for name in names) == len(rows)
        assert all(
            name == "manifest.csv" or name.startswith(("images/", "masks/")) for name in names
        )
        header = archive.read("manifest.csv").decode("utf-8").splitlines()[0]
        assert tuple(header.split(",")) == MANIFEST_COLUMNS
    assert zip_path.stat().st_size > 0


def test_all_masks_are_256_012(mini_package) -> None:
    _, _, _, package_dir, rows = mini_package
    for row in rows:
        with Image.open(package_dir / row["image"]) as img:
            assert img.size == (SIZE, SIZE)
            assert img.mode == "RGB"
        with Image.open(package_dir / row["mask"]) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        assert mask.shape == (SIZE, SIZE)
        assert {int(v) for v in np.unique(mask)} <= {0, 1, 2}
        if row["source_type"] == "pv_seg_partial":
            assert {int(v) for v in np.unique(mask)} <= {0, 1}
        if row["source_type"] == "ds16":
            assert int((mask > 0).sum()) > 0


def test_ds18_healthy_has_no_lesion_and_share(mini_package) -> None:
    _, report, _, package_dir, rows = mini_package
    healthy = [row for row in rows if row["source_type"] == "ds18_healthy"]
    diseased = [row for row in rows if row["source_type"] == "ds18_diseased"]
    ds18 = [row for row in rows if row["source_type"].startswith("ds18_")]
    assert healthy and diseased
    for row in healthy:
        with Image.open(package_dir / row["mask"]) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        assert int((mask == 2).sum()) == 0
        assert int((mask > 0).sum()) > 0
    for row in diseased:
        with Image.open(package_dir / row["mask"]) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        assert int((mask == 2).sum()) > 0
    assert abs(len(healthy) / len(ds18) - 0.20) <= 0.02
    assert report["ds18"]["healthy_share"] == pytest.approx(0.20, abs=0.02)


def test_pv_seg_area_filter_rejects_outliers(mini_package) -> None:
    _, report, metadata, _, rows = mini_package
    assert report["seg_area_filter_rejected"] == len(metadata["bad"])
    present = {row["source_relpath"] for row in rows if row["source_type"] == "pv_seg_partial"}
    assert not (present & metadata["bad"])
    assert metadata["healthy"] <= present
    assert report["pv_seg_partial"]["train"] + report["pv_seg_partial"]["devval"] == len(present)


def test_zero_leakage_and_split_disjointness(mini_package) -> None:
    _, report, metadata, _, rows = mini_package
    sources = {row["source_relpath"] for row in rows}
    assert not (sources & metadata["val"])
    assert not (sources & metadata["bad"])
    for source in ("val", "excluded_near_dup", "ds17_val20"):
        assert all(value == 0 for value in report["leakage"][source].values())
    assert all(value == 0 for value in report["train_vs_devval"].values())
    assert report["train_vs_devval"]["group_id"] == 0
    assert report["train_vs_devval"]["leaf_id"] == 0
    assert report["train_vs_devval"]["sha256"] == 0

    def collect(split: str, key: str) -> set[str]:
        return {row[key] for row in rows if row["split"] == split}

    assert not (collect("train", "source_group_id") & collect("devval", "source_group_id"))
    assert not (collect("train", "source_leaf_id") & collect("devval", "source_leaf_id"))


def test_gate_a_artifacts(mini_package) -> None:
    cfg, _, _, _, _ = mini_package
    gate_dir = cfg.out_dir / "gate_a"
    for name in ("gate_a_synth_20.png", "gate_a_seg_20.png", "gate_a_ds16_20.png"):
        with Image.open(gate_dir / name) as img:
            assert img.size == (5 * SIZE, 4 * (SIZE + 22))
    report = json.loads((gate_dir / "gate_a_report.json").read_text(encoding="utf-8"))
    assert report["gate_a_automated_pass"] is True
    assert report["mask_integrity"]["all_masks_256"] is True
    assert report["mask_integrity"]["all_masks_values_012"] is True
    assert report["mask_integrity"]["lesion_outside_leaf"] == 0
    assert report["zip_size_mb"] > 0
    assert len(report["zip_sha256"]) == 64


def test_fill_mask_holes_closes_interior_hole() -> None:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    leaf = (yy - 128) ** 2 + (xx - 128) ** 2 <= 80**2
    hole = (yy - 120) ** 2 + (xx - 140) ** 2 <= 12**2
    assert bool(leaf[hole].all())
    mask = leaf & ~hole
    assert not bool(mask[hole].any())

    filled = _fill_mask_holes(mask)

    assert bool(filled[hole].all())
    assert not bool(filled[4, 4])
    assert not bool(filled[SIZE - 1, SIZE - 1])
    assert bool((filled <= (leaf | hole)).all())
    assert np.array_equal(_fill_mask_holes(leaf), leaf)


@pytest.mark.parametrize("profile", COLOR_PROFILES)
def test_paint_lesions_are_warm_necrotic(profile: str) -> None:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    lesion = (yy - 128) ** 2 + (xx - 128) ** 2 <= 28**2
    halo = ((yy - 128) ** 2 + (xx - 128) ** 2 <= 38**2) & ~lesion
    base = np.full((SIZE, SIZE, 3), (80, 170, 90), dtype=np.uint8)

    palette = np.array(
        [_necrotic_color(random.Random(seed), profile) for seed in range(200)]
    )
    assert np.all(palette[:, 0] >= palette[:, 1])
    assert np.all(palette[:, 1] >= palette[:, 2])

    core = (yy - 128) ** 2 + (xx - 128) ** 2 <= 22**2
    for seed in range(6):
        painted = _paint_lesions(
            random.Random(seed), np.random.default_rng(seed), base, lesion, halo, profile
        )
        mean = painted[core].mean(axis=0)
        assert mean[0] > mean[1] > mean[2], f"seed {seed} produced {mean}"
        assert mean[1] < 170


def test_transplant_preserves_brown_hue() -> None:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    leaf = (yy - 128) ** 2 + (xx - 128) ** 2 <= 92**2
    target = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    target[leaf] = np.array([70.0, 200.0, 90.0], dtype=np.float32)

    patch_rgb = np.zeros((40, 40, 3), dtype=np.float32)
    patch_rgb[...] = np.array([118.0, 74.0, 46.0], dtype=np.float32)
    alpha = np.zeros((40, 40), dtype=np.float32)
    py, px = np.mgrid[0:40, 0:40]
    alpha[(py - 20) ** 2 + (px - 20) ** 2 <= 11**2] = 1.0

    dark_donor = LesionPatch(rgb=patch_rgb, alpha=alpha, donor_luma=60.0)
    bright_donor = LesionPatch(rgb=patch_rgb, alpha=alpha, donor_luma=200.0)

    out, lesion = _transplant_lesion(random.Random(7), target.copy(), leaf, [dark_donor])
    assert int(lesion.sum()) >= 16
    mean = out[lesion].mean(axis=0)
    assert mean[0] > mean[1] > mean[2], f"transplanted hue turned non-brown: {mean}"

    out_bright, lesion_bright = _transplant_lesion(
        random.Random(7), target.copy(), leaf, [bright_donor]
    )
    assert out_bright[lesion_bright].mean() < out[lesion].mean()


def test_collect_lesion_patches_skips_green_donors() -> None:
    image = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    leaf = np.zeros((SIZE, SIZE), dtype=bool)
    leaf[60:140, 60:140] = True
    image[leaf] = np.array([60, 150, 70], dtype=np.uint8)
    image[80:100, 80:100] = np.array([120, 78, 48], dtype=np.uint8)
    image[110:125, 110:125] = np.array([50, 95, 55], dtype=np.uint8)

    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[leaf] = 1
    mask[80:100, 80:100] = 2
    mask[110:125, 110:125] = 2

    sample = Ds16Sample(
        index="01",
        relpath="Tomato___healthy/donor.png",
        leaf_id="leaf",
        group_id="grp",
        sha256="0" * 64,
        cls="Tomato___Early_blight",
        image=image,
        mask=mask,
    )
    patches = _collect_lesion_patches([sample])

    assert len(patches) == 1
    assert patches[0].donor_luma == pytest.approx(float(image[mask == 1].mean()))
    core = patches[0].rgb[patches[0].alpha > 0.9]
    assert core.mean(axis=0)[0] > core.mean(axis=0)[1]


# ---------------------------------------------------------------------------
# B1 policy: halo labelling and real-matched lesion colour
# ---------------------------------------------------------------------------


def _textured_leaf(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A leaf near the image edge, coloured like a PlantVillage healthy leaf (L* ~49, a* ~-15)."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    leaf = ((yy - 120) / 100.0) ** 2 + ((xx - 140) / 70.0) ** 2 <= 1.0
    rng = np.random.default_rng(seed)
    rgb = np.full((SIZE, SIZE, 3), 228.0, dtype=np.float32)
    green = np.array([92.0, 128.0, 80.0], dtype=np.float32)
    rgb[leaf] = green + rng.normal(0.0, 6.0, (int(leaf.sum()), 3))
    return np.clip(rgb, 0, 255).astype(np.uint8), leaf


def _synth_pair(seed: int, profile: str, **kwargs):
    """Synthesize the same sample with and without halo labelling (identical RNG streams)."""
    rgb, leaf = _textured_leaf(seed)
    with_halo = synthesize_sample(
        random.Random(seed),
        np.random.default_rng(seed),
        rgb,
        leaf,
        diseased=True,
        halo_as_lesion=True,
        color_profile=profile,
        **kwargs,
    )
    without = synthesize_sample(
        random.Random(seed),
        np.random.default_rng(seed),
        rgb,
        leaf,
        diseased=True,
        halo_as_lesion=False,
        color_profile=profile,
        **kwargs,
    )
    return leaf, with_halo, without


def _lab(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    lab = lab.astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def test_halo_as_lesion_is_the_default() -> None:
    assert BuildConfig().halo_as_lesion is True
    assert BuildConfig().color_profile == COLOR_PROFILE_B1
    assert _parse_args([]).halo_as_lesion is True
    assert _parse_args([]).color_profile == COLOR_PROFILE_B1
    legacy = _parse_args(["--no-halo-as-lesion", "--color-profile", COLOR_PROFILE_V1])
    assert legacy.halo_as_lesion is False
    assert legacy.color_profile == COLOR_PROFILE_V1
    with pytest.raises(ValueError):
        synthesize_sample(
            random.Random(0),
            np.random.default_rng(0),
            *_textured_leaf(),
            diseased=True,
            color_profile="unknown",
        )


@pytest.mark.parametrize("profile", COLOR_PROFILES)
def test_halo_pixels_become_lesion_inside_leaf_only(profile: str) -> None:
    halo_moved = 0
    for seed in range(24):
        leaf, with_halo, without = _synth_pair(seed, profile)
        # Labelling never changes the pixels, only the mask.
        assert np.array_equal(with_halo.image, without.image)
        lesion_on = with_halo.mask == 2
        lesion_off = without.mask == 2
        assert not (lesion_on & ~leaf).any()
        assert not (lesion_off & ~leaf).any()
        assert np.array_equal(with_halo.mask > 0, leaf)
        # The lesion only grows: every v1 lesion pixel stays lesion.
        assert not (lesion_off & ~lesion_on).any()
        moved = lesion_on & (without.mask == 1)
        assert int(moved.sum()) == int(with_halo.stats["halo_labelled_px"])
        if int(with_halo.stats["halo_px"]) > 0:
            assert int(moved.sum()) >= int(with_halo.stats["halo_px"])
        halo_moved += int(moved.sum())
    assert halo_moved > 0


@pytest.mark.parametrize("profile", COLOR_PROFILES)
def test_no_halo_as_lesion_keeps_halo_as_leaf(profile: str) -> None:
    saw_halo = False
    for seed in range(24):
        leaf, _, without = _synth_pair(seed, profile)
        assert int(without.stats["halo_labelled_px"]) == 0
        assert int((without.mask == 2).sum()) == int(without.stats["lesion_px"])
        if int(without.stats["halo_px"]) > 0:
            saw_halo = True
        assert set(np.unique(without.mask).tolist()) <= {0, 1, 2}
        assert not ((without.mask == 2) & ~leaf).any()
    assert saw_halo


def test_healthy_samples_stay_lesion_free_under_b1() -> None:
    rgb, leaf = _textured_leaf()
    for seed in range(20):
        synth = synthesize_sample(
            random.Random(seed),
            np.random.default_rng(seed),
            rgb,
            leaf,
            diseased=False,
            halo_as_lesion=True,
            color_profile=COLOR_PROFILE_B1,
        )
        assert int((synth.mask == 2).sum()) == 0
        assert int(synth.stats["halo_px"]) == 0
        assert np.array_equal(synth.mask == 1, leaf)


def _lesion_lab(profile: str, halo_as_lesion: bool, n: int = 48) -> np.ndarray:
    rgb, leaf = _textured_leaf()
    pix = []
    for seed in range(n):
        synth = synthesize_sample(
            random.Random(1000 + seed),
            np.random.default_rng(1000 + seed),
            rgb,
            leaf,
            diseased=True,
            halo_as_lesion=halo_as_lesion,
            color_profile=profile,
        )
        pix.append(_lab(synth.image)[synth.mask == 2])
    return np.concatenate(pix)


def test_b1_lesion_colour_moves_toward_real_labels_without_greening() -> None:
    v1 = _lesion_lab(COLOR_PROFILE_V1, halo_as_lesion=False)
    b1 = _lesion_lab(COLOR_PROFILE_B1, halo_as_lesion=True)
    v1_mean, b1_mean = v1.mean(axis=0), b1.mean(axis=0)
    # DS-16 train labels: L* ~40, a* ~-2.4, b* ~19, L*<35 share ~0.39 (ADR-006 section 5-3).
    assert 34.0 <= b1_mean[0] <= 46.0, b1_mean
    assert -6.0 <= b1_mean[1] <= 1.0, b1_mean
    assert 12.0 <= b1_mean[2] <= 28.0, b1_mean
    assert 0.20 <= float((b1[:, 0] < 35).mean()) <= 0.50
    # B1 is lighter and less red than v1.
    assert b1_mean[0] > v1_mean[0]
    assert b1_mean[1] < v1_mean[1]
    assert float((b1[:, 0] < 35).mean()) < float((v1[:, 0] < 35).mean())
    # No green smudges: almost no labelled pixel is as green as the healthy leaf itself.
    assert float((b1[:, 1] < -15).mean()) < 0.05
    leaf_rgb, leaf = _textured_leaf()
    assert b1_mean[1] > float(_lab(leaf_rgb)[leaf][:, 1].mean()) + 8.0


def test_b1_halo_tint_is_warm_olive() -> None:
    tints = np.array([_chlorotic_halo_color(random.Random(seed)) for seed in range(200)])
    assert np.all(tints[:, 0] >= tints[:, 1])
    assert np.all(tints[:, 1] > tints[:, 2])
    assert float(tints[:, 1].max()) < 190.0


def test_build_records_synthesis_policy(mini_package) -> None:
    cfg, report, _, _, _ = mini_package
    policy = report["synthesis_policy"]
    assert policy["policy_id"] == "b1"
    assert policy["halo_as_lesion"] is True
    assert policy["color_profile"] == COLOR_PROFILE_B1
    saved = json.loads((cfg.out_dir / "gate_a" / "gate_a_report.json").read_text(encoding="utf-8"))
    assert saved["synthesis_policy"] == policy
    halo = report["ds18"]["halo_px"]
    assert halo["labelled_lesion"] > 0
    assert halo["labelled_lesion"] <= halo["lesion_total"]


def test_legacy_build_records_v1_policy(tmp_path: Path) -> None:
    cfg, _ = _make_inputs(tmp_path)
    legacy = BuildConfig(
        split_csv=cfg.split_csv,
        ds16_dir=cfg.ds16_dir,
        ds17_val_dir=cfg.ds17_val_dir,
        pv_root=cfg.pv_root,
        out_dir=cfg.out_dir,
        ds18_count=cfg.ds18_count,
        seg_train_count=cfg.seg_train_count,
        seg_devval_count=cfg.seg_devval_count,
        halo_as_lesion=False,
        color_profile=COLOR_PROFILE_V1,
    )
    report = build_package(legacy)
    assert report["gate_a_automated_pass"] is True
    assert report["synthesis_policy"]["policy_id"] == "v1"
    assert report["synthesis_policy"]["halo_as_lesion"] is False
    assert report["ds18"]["halo_px"]["labelled_lesion"] == 0
    assert report["mask_integrity"]["lesion_outside_leaf"] == 0


def test_fit_rgb_upscale_is_bilinear_like_preprocess() -> None:
    """Small sources are upscaled with INTER_LINEAR (SPEC-unet-preprocess.md)."""
    from tools.phase4.build_ds18_package import _fit_rgb

    rng = np.random.default_rng(20261206)
    small = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    out = _fit_rgb(small)
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out, cv2.resize(small, (256, 256), interpolation=cv2.INTER_LINEAR))
    assert not np.array_equal(out, cv2.resize(small, (256, 256), interpolation=cv2.INTER_AREA))


def _append_extra_real_dir(
    root: Path,
    cfg: BuildConfig,
    *,
    name: str = "extra_real",
    rel_override: str | None = None,
    group_override: str | None = None,
) -> Path:
    """Create a synthetic extra real-photo label directory and register train rows."""
    extra_dir = root / name
    with cfg.split_csv.open(encoding="utf-8-sig", newline="") as fp:
        existing_rows = list(csv.DictReader(fp))
    extra_mapping = []
    for offset in range(2):
        cls = "Tomato___Late_blight" if offset == 0 else "Tomato___Septoria_leaf_spot"
        rel = rel_override if (offset == 0 and rel_override) else f"{cls}/{name}_{offset:02d}.png"
        image, mask = _ds16_pair()
        img_name = f"{offset + 1:02d}_{name}.png"
        _write_rgb(extra_dir / "images" / img_name, image)
        mask_path = extra_dir / "masks" / img_name
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask, mode="L").save(mask_path, format="PNG")
        if rel_override and offset == 0:
            match = next(r for r in existing_rows if r["relpath"] == rel_override)
            sha = match["sha256"]
            leaf_id = match["leaf_id"]
        else:
            split_row = _row(rel, cls, 900 + offset, "train", name)
            if group_override and offset == 0:
                split_row["group_id"] = group_override
            existing_rows.append(split_row)
            sha = split_row["sha256"]
            leaf_id = split_row["leaf_id"]
        extra_mapping.append(
            {
                "index": f"{offset + 1:02d}",
                "work_image": img_name,
                "expected_mask": img_name,
                "class": cls,
                "relpath": rel,
                "leaf_id": leaf_id,
                "sha256": sha,
                "split": "train",
            }
        )
    _write_csv(cfg.split_csv, existing_rows, SPLIT_COLUMNS)
    _write_csv(
        extra_dir / "mapping.csv",
        extra_mapping,
        ("index", "work_image", "expected_mask", "class", "relpath", "leaf_id", "sha256", "split"),
    )
    return extra_dir


def test_extra_real_dir_adds_train_only_and_freezes_devval(tmp_path: Path) -> None:
    """Extra manual real labels land in split=train only; base ds16 devval stays frozen."""
    base_cfg, _ = _make_inputs(tmp_path)
    base_report = build_package(base_cfg)
    with Path(base_report["manifest_path"]).open(encoding="utf-8") as fp:
        base_rows = list(csv.DictReader(fp))
    base_devval_rels = sorted(
        r["source_relpath"] for r in base_rows if r["split"] == "devval" and r["source_type"] == "ds16"
    )

    extra_dir = _append_extra_real_dir(tmp_path, base_cfg)
    out2 = tmp_path / "out_extra"
    extra_cfg = BuildConfig(
        split_csv=base_cfg.split_csv,
        ds16_dir=base_cfg.ds16_dir,
        extra_real_dirs=(extra_dir,),
        ds17_val_dir=base_cfg.ds17_val_dir,
        pv_root=base_cfg.pv_root,
        out_dir=out2,
        ds18_count=base_cfg.ds18_count,
        seg_train_count=base_cfg.seg_train_count,
        seg_devval_count=base_cfg.seg_devval_count,
    )
    report = build_package(extra_cfg)
    assert report["gate_a_automated_pass"] is True
    assert report["ds16"]["extra_train"] == 2
    assert report["ds16"]["train"] == base_report["ds16"]["train"] + 2
    assert report["ds16"]["devval"] == base_report["ds16"]["devval"]
    assert all(v == 0 for v in report["train_vs_devval"].values())

    with Path(report["manifest_path"]).open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    devval_rels = sorted(
        r["source_relpath"] for r in rows if r["split"] == "devval" and r["source_type"] == "ds16"
    )
    assert devval_rels == base_devval_rels
    extra_rows = [r for r in rows if r["image"].startswith("images/ds16_x1_")]
    assert len(extra_rows) == 2
    assert all(r["split"] == "train" and r["full"] == "1" and r["source_type"] == "ds16" for r in extra_rows)


def test_extra_real_dir_rejects_duplicates_devval_group_and_ds17(tmp_path: Path) -> None:
    """Extra real directories refuse duplicates, devval group leakage, and DS-17 paths."""
    base_cfg, _ = _make_inputs(tmp_path)
    base_report = build_package(base_cfg)
    with Path(base_report["manifest_path"]).open(encoding="utf-8") as fp:
        base_rows = list(csv.DictReader(fp))
    devval_row = next(r for r in base_rows if r["split"] == "devval" and r["source_type"] == "ds16")

    # 1. Duplicate relpath with base DS-16
    dup_dir = _append_extra_real_dir(tmp_path, base_cfg, name="dup", rel_override=devval_row["source_relpath"])
    with pytest.raises(AssertionError, match="duplicates base DS-16"):
        build_package(BuildConfig(**{**base_cfg.__dict__, "extra_real_dirs": (dup_dir,), "out_dir": tmp_path / "o1"}))

    # 2. Shares group_id with a frozen devval DS-16 leaf
    grp_dir = _append_extra_real_dir(tmp_path, base_cfg, name="grp", group_override=devval_row["source_group_id"])
    with pytest.raises(AssertionError, match="shares devval group"):
        build_package(BuildConfig(**{**base_cfg.__dict__, "extra_real_dirs": (grp_dir,), "out_dir": tmp_path / "o2"}))

    # 3. DS-17 path rejected before any read
    bad_ds17 = tmp_path / "03_ds17_val_20"
    bad_ds17.mkdir()
    with pytest.raises(PermissionError, match="DS-17"):
        build_package(BuildConfig(**{**base_cfg.__dict__, "extra_real_dirs": (bad_ds17,), "out_dir": tmp_path / "o3"}))


def test_parse_args_extra_real_dir_repeatable() -> None:
    cfg = _parse_args(["--extra-real-dir", "dir_a", "--extra-real-dir", "dir_b"])
    assert cfg.extra_real_dirs == (Path("dir_a"), Path("dir_b"))


def test_blacklist_overlap_detects_manifest_source_columns() -> None:
    """Gate A leakage check must catch val/excluded/ds17 rows in manifest source_* columns."""
    bl = Blacklist()
    bl.add_rows(
        "val",
        [
            {
                "relpath": "Tomato___healthy/val_leaf.jpg",
                "sha256": "sha_val_1",
                "seg_sha256": "seg_val_1",
                "leaf_id": "leaf_val_1",
                "group_id": "grp_val_1",
            }
        ],
    )
    bl.add_rows(
        "excluded_near_dup",
        [
            {
                "relpath": "Tomato___Late_blight/dup_leaf.jpg",
                "sha256": "sha_dup_1",
                "seg_sha256": "seg_dup_1",
                "leaf_id": "leaf_dup_1",
                "group_id": "grp_dup_1",
            }
        ],
    )
    bl.add_rows(
        "ds17_val20",
        [
            {
                "relpath": "Tomato___Early_blight/ds17_leaf.jpg",
                "sha256": "sha_ds17_1",
                "leaf_id": "leaf_ds17_1",
                "group_id": "grp_ds17_1",
            }
        ],
    )

    clean_manifest = [
        dict(
            zip(
                MANIFEST_COLUMNS,
                (
                    "train",
                    "images/ok.png",
                    "masks/ok.png",
                    "1",
                    "ds16",
                    "Tomato___healthy/clean_leaf.jpg",
                    "leaf_clean_1",
                    "grp_clean_1",
                    "sha_clean_1",
                ),
                strict=True,
            )
        )
    ]
    for source in ("val", "excluded_near_dup", "ds17_val20"):
        assert all(v == 0 for v in bl.overlap(clean_manifest, source).values())

    leaked_val = [
        *clean_manifest,
        dict(
            zip(
                MANIFEST_COLUMNS,
                (
                    "train",
                    "images/leaked_val.png",
                    "masks/leaked_val.png",
                    "1",
                    "ds18_healthy",
                    "Tomato___healthy/val_leaf.jpg",
                    "leaf_val_1",
                    "grp_val_1",
                    "sha_val_1",
                ),
                strict=True,
            )
        ),
    ]
    val_hits = bl.overlap(leaked_val, "val")
    assert val_hits["relpaths"] == 1
    assert val_hits["sha256s"] == 1
    assert val_hits["leaf_ids"] == 1
    assert val_hits["group_ids"] == 1

    leaked_dup = [
        dict(
            zip(
                MANIFEST_COLUMNS,
                (
                    "train",
                    "images/leaked_dup.png",
                    "masks/leaked_dup.png",
                    "0",
                    "pv_seg_partial",
                    "Tomato___Late_blight/dup_leaf.jpg",
                    "leaf_dup_1",
                    "grp_dup_1",
                    "seg_dup_1",
                ),
                strict=True,
            )
        )
    ]
    dup_hits = bl.overlap(leaked_dup, "excluded_near_dup")
    assert dup_hits["relpaths"] == 1
    assert dup_hits["seg_sha256s"] == 1
    assert dup_hits["leaf_ids"] == 1
    assert dup_hits["group_ids"] == 1

    leaked_ds17 = [
        dict(
            zip(
                MANIFEST_COLUMNS,
                (
                    "devval",
                    "images/leaked_ds17.png",
                    "masks/leaked_ds17.png",
                    "1",
                    "ds16",
                    "Tomato___Early_blight/ds17_leaf.jpg",
                    "leaf_ds17_1",
                    "grp_ds17_1",
                    "sha_ds17_1",
                ),
                strict=True,
            )
        )
    ]
    ds17_hits = bl.overlap(leaked_ds17, "ds17_val20")
    assert ds17_hits["relpaths"] == 1
    assert ds17_hits["sha256s"] == 1
    assert ds17_hits["leaf_ids"] == 1
    assert ds17_hits["group_ids"] == 1
    assert bl.hits(leaked_ds17[0]) == {
        "ds17_val20": ["relpath", "sha256", "leaf_id", "group_id"]
    }

"""Synthetic-only tests for the Phase 4 DS-18 package builder."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.phase4.build_ds18_package import (
    MANIFEST_COLUMNS,
    BuildConfig,
    Ds16Sample,
    LesionPatch,
    _assert_safe_path,
    _collect_lesion_patches,
    _fill_mask_holes,
    _necrotic_color,
    _paint_lesions,
    _transplant_lesion,
    build_package,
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


def test_paint_lesions_are_warm_necrotic() -> None:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    lesion = (yy - 128) ** 2 + (xx - 128) ** 2 <= 28**2
    halo = ((yy - 128) ** 2 + (xx - 128) ** 2 <= 38**2) & ~lesion
    base = np.full((SIZE, SIZE, 3), (80, 170, 90), dtype=np.uint8)

    palette = np.array([_necrotic_color(random.Random(seed)) for seed in range(200)])
    assert np.all(palette[:, 0] >= palette[:, 1])
    assert np.all(palette[:, 1] >= palette[:, 2])

    core = (yy - 128) ** 2 + (xx - 128) ** 2 <= 22**2
    for seed in range(6):
        painted = _paint_lesions(
            random.Random(seed), np.random.default_rng(seed), base, lesion, halo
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

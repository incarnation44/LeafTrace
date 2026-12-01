"""Unit and verification tests for Phase 1 inventory, leaf identity, CCMT cleaning, and split_v1."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from tools.data.clean_ccmt import clean_ccmt
from tools.data.inventory import run_inventory
from tools.data.leaf_id import canonical_stem, leaf_id
from tools.data.split_v1 import (
    HEALTHY_CLASS,
    SYMPTOMATIC_CLASSES,
    SplitRecord,
    run_split_v1,
    verify_no_leakage,
)


def _save_solid_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


def test_leaf_id_and_canonical_stem() -> None:
    """Verify Target Spot prefix normalization, whitespace handling, and paired stem extraction."""
    leaf_map = {
        "com.g_fl 8310": ["Tomato___Target_Spot:::243.0"],
        "ghlb leaf 10 day 6": ["Tomato___Late_blight:::19.0", "Potato___Late_blight:::1.0"],
    }
    ts_name = "002213fb-b620-4593-b9ac-6a6cc119b100___Com.G_TgS_FL 8310.JPG"
    assert leaf_id(ts_name, "Tomato___Target_Spot", leaf_map) == "Tomato___Target_Spot:::243.0"

    lb_name = "d0badc95-d04c-457b-8db8-aa6e198f4bd6___GHLB   Leaf 10 Day 6.jpeg"
    assert leaf_id(lb_name, "Tomato___Late_blight", leaf_map) == "Tomato___Late_blight:::19.0"
    assert leaf_id("abc___unknown_999.jpg", "Tomato___healthy", leaf_map) is None

    assert canonical_stem(ts_name) == canonical_stem(
        "002213fb-b620-4593-b9ac-6a6cc119b100___Com.G_TgS_FL 8310_final_masked.jpg"
    )
    assert canonical_stem("abc___leaf.jpeg") == canonical_stem("abc___leaf_final_masked.jpg")


def test_inventory_and_clean_ccmt_synthetic(tmp_path: Path) -> None:
    """Verify inventory detects corrupt and exact-duplicate files and clean_ccmt filters them out."""
    raw_dir = tmp_path / "ccmt_raw"
    _save_solid_png(raw_dir / "healthy" / "h1.png", (10, 120, 10))
    _save_solid_png(raw_dir / "healthy" / "h1_dup.png", (10, 120, 10))
    _save_solid_png(raw_dir / "septoria leaf spot" / "s1.png", (90, 60, 20))
    bad_file = raw_dir / "septoria leaf spot" / "broken.jpg"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"not a valid jpeg image")

    raw_csv = tmp_path / "raw_inv.csv"
    stats = run_inventory(raw_dir, raw_csv)
    assert stats == {"images": 4, "bad": 1, "exact_dup": 1}

    clean_dir = tmp_path / "ccmt_clean"
    clean_csv = tmp_path / "clean_inv.csv"
    summary = clean_ccmt(raw_dir, raw_csv, clean_dir, clean_csv)
    assert summary["raw_total"] == 4
    assert summary["removed_bad"] == 1
    assert summary["removed_dup"] == 1
    assert summary["clean_total"] == 2
    assert summary["per_class"] == {"healthy": 1, "septoria leaf spot": 1}


def test_split_v1_synthetic_leak_free(tmp_path: Path) -> None:
    """Verify synthetic split_v1 enforces zero leakage, unmapped=train, and subset counts."""
    color_csv = tmp_path / "color.csv"
    seg_csv = tmp_path / "seg.csv"
    ccmt_raw_csv = tmp_path / "ccmt_raw.csv"
    ccmt_clean_csv = tmp_path / "ccmt_clean.csv"
    ds19_csv = tmp_path / "ds19.csv"
    leaf_map_path = tmp_path / "leaf-map.json"

    leaf_map: dict[str, list[str]] = {}
    color_rows: list[list[object]] = []
    seg_rows: list[list[object]] = []

    def add_pair(cls: str, key: str, map_key: str, leaf_num: int, seq_id: int, mapped: bool) -> None:
        uid = f"u{seq_id:05d}"
        cname = f"{uid}___{key}.JPG"
        sname = f"{uid}___{key}_final_masked.jpg"
        sha = f"sha_{cls}_{seq_id:05d}"
        seg_sha = f"seg_{cls}_{seq_id:05d}"
        color_rows.append([f"{cls}/{cname}", cls, 100, sha, 256, 256, "ok", ""])
        seg_rows.append([f"{cls}/{sname}", cls, 100, seg_sha, 256, 256, "ok", ""])
        if mapped:
            leaf_val = f"{cls}:::{leaf_num}"
            entries = leaf_map.setdefault(map_key.lower(), [])
            if leaf_val not in entries:
                entries.append(leaf_val)

    seq = 0
    for cls in SYMPTOMATIC_CLASSES:
        short = cls.replace("Tomato___", "")
        for leaf_i in range(50):
            if cls == "Tomato___Target_Spot":
                fname_key = f"Com.G_TgS_FL_{leaf_i}"
                map_key = f"Com.G_FL_{leaf_i}"
            else:
                fname_key = f"{short}_{leaf_i}"
                map_key = fname_key
            for _angle in range(5):
                seq += 1
                add_pair(cls, fname_key, map_key, leaf_i, seq, mapped=True)
        for unmapped_i in range(4):
            seq += 1
            add_pair(cls, f"unmapped_{short}_{unmapped_i}", "", unmapped_i, seq, mapped=False)

    for leaf_i in range(250):
        seq += 1
        add_pair(HEALTHY_CLASS, f"hl_{leaf_i}", f"hl_{leaf_i}", leaf_i, seq, mapped=True)

    header = ["relpath", "class", "bytes", "sha256", "w", "h", "status", "dup_of"]
    for csv_path, rows in ((color_csv, color_rows), (seg_csv, seg_rows)):
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            wr = csv.writer(fp)
            wr.writerow(header)
            wr.writerows(rows)

    ccmt_rows = [
        [f"septoria leaf spot/s{i}.jpg", "septoria leaf spot", 100, f"csha_s{i}", 400, 400, "ok", ""]
        for i in range(12)
    ] + [
        [f"healthy/h{i}.jpg", "healthy", 100, f"csha_h{i}", 400, 400, "ok", ""]
        for i in range(6)
    ]
    for csv_path in (ccmt_raw_csv, ccmt_clean_csv):
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            wr = csv.writer(fp)
            wr.writerow(header)
            wr.writerows(ccmt_rows)

    with ds19_csv.open("w", newline="", encoding="utf-8") as fp:
        csv.writer(fp).writerow(header)

    leaf_map_path.write_text(json.dumps(leaf_map), encoding="utf-8")

    manifest = run_split_v1(
        ds01_color_csv=color_csv,
        ds01_seg_csv=seg_csv,
        leaf_map_path=leaf_map_path,
        ds05_ccmt_raw_csv=ccmt_raw_csv,
        ds05_ccmt_clean_csv=ccmt_clean_csv,
        ds19_csv=ds19_csv,
        ds01_color_dir=None,
        work_phase1_dir=tmp_path / "work_p1",
        manifest_out=tmp_path / "DATASET_MANIFEST.json",
    )
    assert manifest["verification"]["leakage_checks_passed"] is True
    assert manifest["verification"]["healthy_test_unique_leaves"] >= 75

    dev_csv = tmp_path / "work_p1" / "split_v1_dev.csv"
    with dev_csv.open(newline="", encoding="utf-8") as fp:
        dev_splits = {r["split"] for r in csv.DictReader(fp)}
    assert "test" not in dev_splits

    full_csv = tmp_path / "work_p1" / "test_manifest_pending_seal" / "split_v1_full.csv"
    with full_csv.open(newline="", encoding="utf-8") as fp:
        loaded = [
            SplitRecord(
                relpath=r["relpath"],
                seg_relpath=r["seg_relpath"],
                cls=r["class"],
                leaf_id=r["leaf_id"] or None,
                sha256=r["sha256"],
                seg_sha256=r["seg_sha256"],
                target_spot_fixed=r["target_spot_fixed"] == "1",
                group_id=r["group_id"],
                split=r["split"],
            )
            for r in csv.DictReader(fp)
        ]
    verify_no_leakage(loaded)


def test_real_manifest_and_full_split_if_present() -> None:
    """Validate committed DATASET_MANIFEST.json and local split_v1_full.csv when available."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "data" / "DATASET_MANIFEST.json"
    if not manifest_path.is_file():
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["verification"]["leakage_checks_passed"] is True
    assert manifest["verification"]["healthy_test_unique_leaves"] >= 75
    assert manifest["subset_counts"] == {
        "ds16_train_20": 20,
        "pilot_5": 5,
        "ds17_val_20": 20,
        "ds17_relabel_10": 10,
        "target_spot_eye_check_10": 10,
        "ds02_test_30": 30,
        "healthy_test_75": 75,
        "perturb_test_300": 300,
        "ds20_ccmt_15": 15,
    }

    full_csv = Path("D:/LeafTrace_work/phase1/test_manifest_pending_seal/split_v1_full.csv")
    if full_csv.is_file():
        with full_csv.open(newline="", encoding="utf-8") as fp:
            loaded = [
                SplitRecord(
                    relpath=r["relpath"],
                    seg_relpath=r["seg_relpath"],
                    cls=r["class"],
                    leaf_id=r["leaf_id"] or None,
                    sha256=r["sha256"],
                    seg_sha256=r["seg_sha256"],
                    target_spot_fixed=r["target_spot_fixed"] == "1",
                    group_id=r["group_id"],
                    split=r["split"],
                )
                for r in csv.DictReader(fp)
            ]
        verify_no_leakage(loaded)

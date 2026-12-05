"""누수 차단 분할(split_v1) 및 데이터 카드(DATASET_MANIFEST.json) 생성."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from leaftrace.paths import data_root, work_root
from tools.data.leaf_id import canonical_stem, leaf_id, load_map

SEED = 20261127
PHASH_THRESHOLD = 6
PHASH_FALLBACK_RATIO = 0.20

SYMPTOMATIC_CLASSES = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
)
HEALTHY_CLASS = "Tomato___healthy"
ODD_CLASSES = (*SYMPTOMATIC_CLASSES, HEALTHY_CLASS)

_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_BIT_WEIGHTS = np.uint64(1) << np.arange(63, -1, -1, dtype=np.uint64)

SPLIT_COLUMNS = [
    "relpath",
    "seg_relpath",
    "class",
    "leaf_id",
    "group_id",
    "sha256",
    "seg_sha256",
    "split",
    "target_spot_fixed",
]


@dataclass
class SplitRecord:
    """Single DS-01 ODD item paired with segmented path and atomic group metadata."""

    relpath: str
    seg_relpath: str
    cls: str
    leaf_id: str | None
    sha256: str
    seg_sha256: str
    target_spot_fixed: bool
    group_id: str = ""
    split: str = ""


class _UnionFind:
    """Disjoint-set structure for merging identical leaf IDs and SHA-256 hashes."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _summarize_inventory(rows: list[dict[str, str]]) -> dict[str, object]:
    ok_rows = [r for r in rows if r["status"] == "ok"]
    bad_rows = [r for r in rows if r["status"] != "ok"]
    dup_rows = [r for r in rows if r["dup_of"]]
    per_class: dict[str, int] = defaultdict(int)
    for row in ok_rows:
        per_class[row["class"]] += 1
    return {
        "total": len(rows),
        "ok": len(ok_rows),
        "bad": len(bad_rows),
        "exact_dup": len(dup_rows),
        "per_class_ok": dict(sorted(per_class.items())),
    }


def _dct_hash64(gray32: np.ndarray) -> int:
    dct = cv2.dct(gray32.astype(np.float32))
    low_freq = dct[:8, :8].reshape(-1)
    median = float(np.median(low_freq[1:]))
    bits = (low_freq > median).astype(np.uint64)
    return int(np.bitwise_or.reduce(bits * _BIT_WEIGHTS))


def _compute_phash_d4(image_path: Path) -> list[int]:
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to decode image for pHash: {image_path}")
    resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    hashes: list[int] = []
    for k in range(4):
        rot = np.rot90(resized, k)
        hashes.append(_dct_hash64(rot))
        hashes.append(_dct_hash64(np.fliplr(rot)))
    return hashes


def _hamming_min_against(query_hashes: np.ndarray, ref_hashes: np.ndarray) -> np.ndarray:
    """Compute min Hamming distance from each query uint64 hash to any ref uint64 hash."""
    if len(query_hashes) == 0 or len(ref_hashes) == 0:
        return np.full(len(query_hashes), 64, dtype=np.int32)
    min_dists = np.full(len(query_hashes), 64, dtype=np.int32)
    chunk = 256
    for start in range(0, len(query_hashes), chunk):
        q = query_hashes[start : start + chunk, None]
        xor_vals = np.bitwise_xor(q, ref_hashes[None, :]).view(np.uint8).reshape(
            len(q), len(ref_hashes), 8
        )
        dists = _POPCOUNT_LUT[xor_vals].sum(axis=2, dtype=np.int32)
        min_dists[start : start + chunk] = dists.min(axis=1)
    return min_dists


def _build_records(
    color_rows: list[dict[str, str]],
    seg_rows: list[dict[str, str]],
    leaf_map: dict[str, list[str]],
) -> tuple[list[SplitRecord], int]:
    seg_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for row in seg_rows:
        if row["status"] != "ok" or row["class"] not in ODD_CLASSES:
            continue
        seg_lookup[(row["class"], canonical_stem(row["relpath"]))] = row

    records: list[SplitRecord] = []
    missing_seg = 0
    for row in color_rows:
        if row["status"] != "ok" or row["class"] not in ODD_CLASSES:
            continue
        cls = row["class"]
        fname = Path(row["relpath"]).name
        seg = seg_lookup.get((cls, canonical_stem(fname)))
        if seg is None:
            missing_seg += 1
        lid = leaf_id(fname, cls, leaf_map)
        ts_fixed = cls == "Tomato___Target_Spot" and "com.g_tgs_fl" in fname.lower() and lid is not None
        records.append(
            SplitRecord(
                relpath=row["relpath"],
                seg_relpath=seg["relpath"] if seg else "",
                cls=cls,
                leaf_id=lid,
                sha256=row["sha256"],
                seg_sha256=seg["sha256"] if seg else "",
                target_spot_fixed=ts_fixed,
            )
        )
    return records, missing_seg


def _assign_groups(records: list[SplitRecord]) -> dict[str, list[SplitRecord]]:
    uf = _UnionFind(len(records))
    by_leaf: dict[str, int] = {}
    by_sha: dict[str, int] = {}
    for idx, rec in enumerate(records):
        if rec.leaf_id is not None:
            if rec.leaf_id in by_leaf:
                uf.union(idx, by_leaf[rec.leaf_id])
            else:
                by_leaf[rec.leaf_id] = idx
        if rec.sha256 in by_sha:
            uf.union(idx, by_sha[rec.sha256])
        else:
            by_sha[rec.sha256] = idx

    roots: dict[int, list[SplitRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        roots[uf.find(idx)].append(rec)

    ordered_roots = sorted(roots.values(), key=lambda grp: min(r.relpath for r in grp))
    groups: dict[str, list[SplitRecord]] = {}
    for g_idx, grp in enumerate(ordered_roots, start=1):
        gid = f"grp_{g_idx:05d}"
        for rec in grp:
            rec.group_id = gid
        groups[gid] = grp
    return groups


def _split_groups(groups: dict[str, list[SplitRecord]], seed: int) -> None:
    by_class_mapped: dict[str, list[str]] = defaultdict(list)
    for gid, grp in groups.items():
        has_leaf = any(r.leaf_id is not None for r in grp)
        if not has_leaf:
            for rec in grp:
                rec.split = "train"
            continue
        primary_cls = min({r.cls for r in grp})
        by_class_mapped[primary_cls].append(gid)

    rng = random.Random(seed)
    for cls in ODD_CLASSES:
        gids = sorted(by_class_mapped[cls])
        rng.shuffle(gids)
        n = len(gids)
        test_n = max(75, round(n * 0.30)) if cls == HEALTHY_CLASS else round(n * 0.30)
        val_n = round(n * 0.20)
        train_n = n - val_n - test_n
        if train_n <= 0 or val_n <= 0 or test_n <= 0:
            raise ValueError(f"Insufficient mapped groups for {cls}: total={n}")

        for gid in gids[:train_n]:
            for rec in groups[gid]:
                rec.split = "train"
        for gid in gids[train_n : train_n + val_n]:
            for rec in groups[gid]:
                rec.split = "val"
        for gid in gids[train_n + val_n :]:
            for rec in groups[gid]:
                rec.split = "test"


def _apply_phash_guard(
    records: list[SplitRecord],
    ds01_color_dir: Path,
    threshold: int = PHASH_THRESHOLD,
) -> dict[str, object]:
    eval_recs = [r for r in records if r.split in {"val", "test"}]
    unmapped_train = [r for r in records if r.split == "train" and r.leaf_id is None]
    if not unmapped_train or not eval_recs:
        return {
            "checked_unmapped_train": len(unmapped_train),
            "eval_reference_images": len(eval_recs),
            "flagged": 0,
            "fallback_applied": False,
        }

    eval_hashes: list[int] = []
    for rec in eval_recs:
        eval_hashes.extend(_compute_phash_d4(ds01_color_dir / rec.relpath))
    ref_arr = np.array(eval_hashes, dtype=np.uint64)

    query_hashes = np.array(
        [_compute_phash_d4(ds01_color_dir / rec.relpath)[0] for rec in unmapped_train],
        dtype=np.uint64,
    )
    min_dists = _hamming_min_against(query_hashes, ref_arr)
    flagged_idx = [i for i, dist in enumerate(min_dists) if int(dist) <= threshold]
    fallback = len(flagged_idx) > len(unmapped_train) * PHASH_FALLBACK_RATIO
    if not fallback:
        for i in flagged_idx:
            unmapped_train[i].split = "excluded_near_dup"

    return {
        "checked_unmapped_train": len(unmapped_train),
        "eval_reference_images": len(eval_recs),
        "flagged": len(flagged_idx),
        "fallback_applied": fallback,
    }


def verify_no_leakage(records: list[SplitRecord]) -> dict[str, object]:
    """Assert zero overlap in leaf_id, sha256, and group_id across train, val, and test."""
    splits = ("train", "val", "test")
    by_split = {s: [r for r in records if r.split == s] for s in splits}

    unmapped_eval = [
        r.relpath for s in ("val", "test") for r in by_split[s] if r.leaf_id is None
    ]
    if unmapped_eval:
        raise AssertionError(f"Unmapped records found in val/test: {len(unmapped_eval)}")

    for idx, left in enumerate(splits):
        for right in splits[idx + 1 :]:
            left_leaves = {r.leaf_id for r in by_split[left] if r.leaf_id is not None}
            right_leaves = {r.leaf_id for r in by_split[right] if r.leaf_id is not None}
            if left_leaves & right_leaves:
                raise AssertionError(f"Leaf ID overlap between {left} and {right}")

            left_sha = {r.sha256 for r in by_split[left]}
            right_sha = {r.sha256 for r in by_split[right]}
            if left_sha & right_sha:
                raise AssertionError(f"SHA-256 overlap between {left} and {right}")

            left_grp = {r.group_id for r in by_split[left]}
            right_grp = {r.group_id for r in by_split[right]}
            if left_grp & right_grp:
                raise AssertionError(f"Group ID overlap between {left} and {right}")

    healthy_test_leaves = {
        r.leaf_id
        for r in by_split["test"]
        if r.cls == HEALTHY_CLASS and r.leaf_id is not None
    }
    if len(healthy_test_leaves) < 75:
        raise AssertionError(f"Healthy test leaves < 75: {len(healthy_test_leaves)}")

    return {
        "leakage_checks_passed": True,
        "healthy_test_unique_leaves": len(healthy_test_leaves),
    }


def _write_records_csv(path: Path, records: list[SplitRecord]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(SPLIT_COLUMNS)
        for rec in records:
            writer.writerow(
                [
                    rec.relpath,
                    rec.seg_relpath,
                    rec.cls,
                    rec.leaf_id or "",
                    rec.group_id,
                    rec.sha256,
                    rec.seg_sha256,
                    rec.split,
                    "1" if rec.target_spot_fixed else "0",
                ]
            )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pick_unique_leaves(
    records: list[SplitRecord],
    cls: str,
    split: str,
    count: int,
    seed_offset: int,
) -> list[SplitRecord]:
    by_leaf: dict[str, list[SplitRecord]] = defaultdict(list)
    for rec in records:
        if rec.cls == cls and rec.split == split and rec.leaf_id is not None:
            by_leaf[rec.leaf_id].append(rec)
    leaves = sorted(by_leaf)
    rng = random.Random(SEED + seed_offset)
    rng.shuffle(leaves)
    if len(leaves) < count:
        raise ValueError(f"Not enough unique leaves for {cls} ({split}): {len(leaves)} < {count}")
    return [min(by_leaf[lid], key=lambda r: r.relpath) for lid in leaves[:count]]


def _build_subsets(
    records: list[SplitRecord],
    ccmt_clean_rows: list[dict[str, str]],
) -> dict[str, list[SplitRecord] | list[dict[str, str]]]:
    ds16: list[SplitRecord] = []
    pilot5: list[SplitRecord] = []
    ds17: list[SplitRecord] = []
    ds17_relabel: list[SplitRecord] = []
    ds02: list[SplitRecord] = []
    perturb300: list[SplitRecord] = []

    for idx, cls in enumerate(SYMPTOMATIC_CLASSES):
        c16 = _pick_unique_leaves(records, cls, "train", 4, 100 + idx)
        ds16.extend(c16)
        pilot5.append(c16[0])

        c17 = _pick_unique_leaves(records, cls, "val", 4, 200 + idx)
        ds17.extend(c17)
        ds17_relabel.extend(c17[:2])

        c02 = _pick_unique_leaves(records, cls, "test", 6, 300 + idx)
        ds02.extend(c02)

        pool = sorted(
            [r for r in records if r.cls == cls and r.split == "test"],
            key=lambda r: r.relpath,
        )
        rng = random.Random(SEED + 400 + idx)
        rng.shuffle(pool)
        if len(pool) < 60:
            raise ValueError(f"Not enough test images for perturb_test_300 in {cls}: {len(pool)}")
        perturb300.extend(pool[:60])

    healthy75 = _pick_unique_leaves(records, HEALTHY_CLASS, "test", 75, 500)

    ts_fixed_dev = [
        r for r in records if r.target_spot_fixed and r.split in {"train", "val"}
    ]
    ts_eye_check10 = _pick_unique_leaves(ts_fixed_dev, "Tomato___Target_Spot", "train", 10, 600)

    ccmt_septoria = sorted(
        [r for r in ccmt_clean_rows if r["status"] == "ok" and r["class"] == "septoria leaf spot"],
        key=lambda r: r["relpath"],
    )
    ccmt_healthy = sorted(
        [r for r in ccmt_clean_rows if r["status"] == "ok" and r["class"] == "healthy"],
        key=lambda r: r["relpath"],
    )
    rng_ccmt = random.Random(SEED + 700)
    rng_ccmt.shuffle(ccmt_septoria)
    rng_ccmt.shuffle(ccmt_healthy)
    ds20 = ccmt_septoria[:10] + ccmt_healthy[:5]

    return {
        "ds16_train_20": ds16,
        "pilot_5": pilot5,
        "ds17_val_20": ds17,
        "ds17_relabel_10": ds17_relabel,
        "target_spot_eye_check_10": ts_eye_check10,
        "ds02_test_30": ds02,
        "healthy_test_75": healthy75,
        "perturb_test_300": perturb300,
        "ds20_ccmt_15": ds20,
    }


def _write_ds20_csv(path: Path, rows: list[dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["relpath", "class", "bytes", "sha256", "w", "h"]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([row[f] for f in fields])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summarize_splits(records: list[SplitRecord]) -> dict[str, dict[str, dict[str, int]]]:
    summary: dict[str, dict[str, dict[str, int]]] = {}
    for cls in ODD_CLASSES:
        cls_summary: dict[str, dict[str, int]] = {}
        for split in ("train", "val", "test", "excluded_near_dup"):
            sub = [r for r in records if r.cls == cls and r.split == split]
            cls_summary[split] = {
                "images": len(sub),
                "unique_leaves": len({r.leaf_id for r in sub if r.leaf_id is not None}),
                "unmapped_images": sum(1 for r in sub if r.leaf_id is None),
                "groups": len({r.group_id for r in sub}),
            }
        summary[cls] = cls_summary
    return summary


def run_split_v1(
    ds01_color_csv: Path,
    ds01_seg_csv: Path,
    leaf_map_path: Path,
    ds05_ccmt_raw_csv: Path,
    ds05_ccmt_clean_csv: Path,
    ds19_csv: Path,
    ds01_color_dir: Path | None,
    work_phase1_dir: Path,
    manifest_out: Path,
) -> dict[str, object]:
    """Build atomic leaf groups, run split_v1, guard against leakage, and write manifest."""
    color_rows = _read_csv_rows(ds01_color_csv)
    seg_rows = _read_csv_rows(ds01_seg_csv)
    ccmt_raw_rows = _read_csv_rows(ds05_ccmt_raw_csv)
    ccmt_clean_rows = _read_csv_rows(ds05_ccmt_clean_csv)
    ds19_rows = _read_csv_rows(ds19_csv)
    leaf_map = load_map(leaf_map_path)

    records, missing_seg = _build_records(color_rows, seg_rows, leaf_map)
    groups = _assign_groups(records)
    _split_groups(groups, SEED)

    phash_stats = (
        _apply_phash_guard(records, ds01_color_dir)
        if ds01_color_dir is not None
        else {"skipped": True}
    )
    leakage_info = verify_no_leakage(records)
    subsets = _build_subsets(records, ccmt_clean_rows)

    dev_records = [r for r in records if r.split != "test"]
    label_dir = work_phase1_dir / "label_lists"
    seal_dir = work_phase1_dir / "test_manifest_pending_seal"

    dev_sha = _write_records_csv(work_phase1_dir / "split_v1_dev.csv", dev_records)
    full_sha = _write_records_csv(seal_dir / "split_v1_full.csv", records)

    subset_counts: dict[str, int] = {}
    for name in ("ds16_train_20", "pilot_5", "ds17_val_20", "ds17_relabel_10", "target_spot_eye_check_10"):
        items = subsets[name]
        _write_records_csv(label_dir / f"{name}.csv", items)  # type: ignore[arg-type]
        subset_counts[name] = len(items)

    for name in ("ds02_test_30", "healthy_test_75", "perturb_test_300"):
        items = subsets[name]
        _write_records_csv(seal_dir / f"{name}.csv", items)  # type: ignore[arg-type]
        subset_counts[name] = len(items)

    ds20_items = subsets["ds20_ccmt_15"]
    _write_ds20_csv(seal_dir / "ds20_ccmt_15.csv", ds20_items)  # type: ignore[arg-type]
    subset_counts["ds20_ccmt_15"] = len(ds20_items)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "seed": SEED,
        "inventories": {
            "ds01_color": _summarize_inventory(color_rows),
            "ds01_segmented": _summarize_inventory(seg_rows),
            "ds05_ccmt_raw": _summarize_inventory(ccmt_raw_rows),
            "ds05_ccmt_clean": _summarize_inventory(ccmt_clean_rows),
            "ds19_paper_bg": _summarize_inventory(ds19_rows),
        },
        "odd_pairing": {
            "total_odd_color_ok": len(records),
            "missing_segmented_pairs": missing_seg,
            "target_spot_fixed_restored": sum(1 for r in records if r.target_spot_fixed),
            "atomic_groups": len(groups),
        },
        "phash_guard": phash_stats,
        "verification": leakage_info,
        "splits_by_class": _summarize_splits(records),
        "subset_counts": subset_counts,
        "artifacts": {
            "split_v1_dev_sha256": dev_sha,
            "split_v1_full_sha256": full_sha,
        },
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str]) -> int:
    """Run split_v1 using standard LeafTrace repository and work directory paths."""
    if len(argv) not in (1, 3):
        print("Usage: uv run python tools/data/split_v1.py [<work_phase1_dir> <manifest_out>]", file=sys.stderr)
        return 2
    repo_root = Path(__file__).resolve().parents[2]
    inv_dir = Path(argv[1]) / "inventory" if len(argv) == 3 else work_root() / "phase1" / "inventory"
    work_dir = Path(argv[1]) if len(argv) == 3 else work_root() / "phase1"
    manifest_out = Path(argv[2]) if len(argv) == 3 else repo_root / "data" / "DATASET_MANIFEST.json"

    manifest = run_split_v1(
        ds01_color_csv=inv_dir / "ds01_color_inventory.csv",
        ds01_seg_csv=inv_dir / "ds01_segmented_inventory.csv",
        leaf_map_path=data_root() / "raw" / "ds01_plantvillage" / "leaf-map.json",
        ds05_ccmt_raw_csv=inv_dir / "ds05_ccmt_raw_inventory.csv",
        ds05_ccmt_clean_csv=inv_dir / "ds05_ccmt_clean_inventory.csv",
        ds19_csv=inv_dir / "ds19_paper_bg_inventory.csv",
        ds01_color_dir=data_root() / "raw" / "ds01_plantvillage" / "color",
        work_phase1_dir=work_dir,
        manifest_out=manifest_out,
    )
    print(json.dumps(manifest["odd_pairing"], ensure_ascii=False))
    print(json.dumps(manifest["phash_guard"], ensure_ascii=False))
    print(json.dumps(manifest["subset_counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

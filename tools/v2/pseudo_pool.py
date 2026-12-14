"""Build the v2 pseudo-label candidate pool from PlantVillage and check it for leaks.

The pool takes only:
  * split ``train`` rows of ``split_v1_dev.csv`` (6 split classes), and
  * every image of the 4 PlantVillage tomato classes that have no split.
It never reads the sealed full split. Val and test rows of the 6 split classes
are excluded because they are not ``train`` rows (test rows are not even in the
dev CSV). Images and groups already used by the training package (real 95 +
synthetic sources, and devval) are dropped too, so a pseudo label never
competes with a hand label.

Usage:
  python tools/v2/pseudo_pool.py --dev-csv <split_v1_dev.csv> --color-root <ds01 color>
      --train-zip <s1_full.zip> --out <pool.csv> --report <report.json>
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from leaftrace.hashing import sha256_file
from leaftrace.paths import assert_safe_path

SPLIT_CLASSES = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___healthy",
)
UNSPLIT_CLASSES = (
    "Tomato___Leaf_Mold",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
)
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def read_dev(path: Path) -> list[dict[str, str]]:
    assert_safe_path(path)
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if any(r["split"] == "test" for r in rows):
        raise AssertionError("split_v1_dev.csv must never contain test rows")
    return rows


def read_train_package(path: Path) -> list[dict[str, str]]:
    assert_safe_path(path)
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("manifest.csv"))
        text = z.read(name).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def build_pool(
    dev_rows: list[dict[str, str]],
    unsplit: list[dict[str, str]],
    package_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Return (pool rows, leak report). Raises AssertionError on any leak."""
    val = [r for r in dev_rows if r["split"] != "train"]
    val_groups = {r["group_id"] for r in val}
    val_sha = {r["sha256"] for r in val}
    used_sha = {r["source_sha256"] for r in package_rows if r.get("source_sha256")}
    used_groups = {r["source_group_id"] for r in package_rows if r.get("source_group_id")}

    pool: list[dict[str, str]] = []
    dropped_used = 0
    for r in dev_rows:
        if r["split"] != "train" or r["class"] not in SPLIT_CLASSES:
            continue
        if r["sha256"] in used_sha or r["group_id"] in used_groups:
            dropped_used += 1
            continue
        pool.append({"relpath": r["relpath"], "class": r["class"], "group_id": r["group_id"],
                     "sha256": r["sha256"], "origin": "split_train"})
    for r in unsplit:
        if r["sha256"] in used_sha:
            dropped_used += 1
            continue
        pool.append({**r, "origin": "unsplit_class"})

    pool_sha = Counter(r["sha256"] for r in pool)
    dup_in_pool = sum(c - 1 for c in pool_sha.values() if c > 1)
    leaks = {
        "pool_groups_in_val": len({r["group_id"] for r in pool if r["group_id"]} & val_groups),
        "pool_sha_in_val": len(set(pool_sha) & val_sha),
        "pool_sha_in_train_package": len(set(pool_sha) & used_sha),
        "pool_groups_in_train_package": len({r["group_id"] for r in pool if r["group_id"]} & used_groups),
        "pool_rows_not_train_split": sum(
            1 for r in pool if r["origin"] == "split_train" and r["class"] not in SPLIT_CLASSES
        ),
    }
    if any(leaks.values()):
        raise AssertionError(f"leak found: {leaks}")
    report = {
        "pool_total": len(pool),
        "per_origin": dict(Counter(r["origin"] for r in pool)),
        "per_class": dict(sorted(Counter(r["class"] for r in pool).items())),
        "dropped_already_in_train_package": dropped_used,
        "duplicate_sha_inside_pool": dup_in_pool,
        "excluded_val_rows": len(val),
        "leaks": leaks,
    }
    return pool, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dev-csv", type=Path, required=True)
    ap.add_argument("--color-root", type=Path, required=True)
    ap.add_argument("--train-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    for p in (a.dev_csv, a.color_root, a.train_zip, a.out, a.report):
        assert_safe_path(p)

    dev_rows = read_dev(a.dev_csv)
    unsplit = []
    for cls in UNSPLIT_CLASSES:
        for p in sorted((a.color_root / cls).iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                unsplit.append({"relpath": f"{cls}/{p.name}", "class": cls, "group_id": "",
                                "sha256": sha256_file(p)})
    pool, report = build_pool(dev_rows, unsplit, read_train_package(a.train_zip))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relpath", "class", "group_id", "sha256", "origin"])
        w.writeheader()
        w.writerows(pool)
    report["pool_csv_sha256"] = sha256_file(a.out)
    report["dev_csv_sha256"] = sha256_file(a.dev_csv)
    report["train_zip_sha256"] = sha256_file(a.train_zip)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

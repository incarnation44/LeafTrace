"""Second leak check for the v2 pseudo-label pool: SHA-256 and D4 pHash against every eval source.

``pseudo_pool.py`` already proved the pool shares no group or SHA-256 with val
and the training package. This adds two checks it left open:

1. Test images. The dev CSV has no test rows and the full split file sits in a
   sealed-pending folder that no tool may read. So the test side is rebuilt as
   "every image of the 6 split classes that is not a dev CSV row". That is test
   plus the 5 near-duplicates ADR-001 already dropped, a superset of test.
2. Near duplicates. Each pool image's pHash (ADR-001: 32x32 gray, 8x8 DCT,
   64 bit) is compared with all 8 D4 variants of every reference image. A
   Hamming distance <= 6 counts as a near duplicate.

References: val rows, the test superset, and every source image of the
training package (the 95 hand-labelled photos and the synthetic sources,
train and devval). Flagged pool images are dropped, the cleaned pool is
written, and the script asserts the cleaned pool has zero SHA-256 and zero
pHash hits.

Usage:
  python tools/v2/leak_phash.py --pool <pseudo_pool.csv> --dev-csv <split_v1_dev.csv>
      --color-root <ds01 color> --train-zip <s1_full.zip> --out <pool_clean.csv> --report <report.json>
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from leaftrace.hashing import sha256_file
from leaftrace.paths import assert_safe_path

PHASH_THRESHOLD = 6
SPLIT_CLASSES = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___healthy",
)
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def _split_v1():
    sys.path.insert(0, str(ROOT))
    return importlib.import_module("tools.data.split_v1")


def refuse_forbidden(*paths: Path) -> None:
    for p in paths:
        try:
            assert_safe_path(p)
        except PermissionError as exc:
            raise SystemExit(str(exc)) from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    assert_safe_path(path)
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_csv_with_fields(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    assert_safe_path(path)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def check(pool, refs, pool_hash, ref_hashes, hamming_min):
    """Return per-reference-set hits. refs/ref_hashes: name -> rows / (n, 8) uint64."""
    if not pool:
        hits = {
            name: {
                "reference_images": len(rows),
                "sha256_hits": 0,
                "phash_hits": 0,
                "phash_hit_examples": [],
                "min_distance_histogram_0_10": [0] * 11,
            }
            for name, rows in refs.items()
        }
        return hits, set()
    pool_sha = {r["sha256"] for r in pool}
    q = np.array([pool_hash[r["relpath"]] for r in pool], dtype=np.uint64)
    hits: dict[str, dict[str, object]] = {}
    flagged: set[str] = set()
    for name, rows in refs.items():
        sha_hit = sorted(pool_sha & {r["sha256"] for r in rows})
        d = (
            hamming_min(q, ref_hashes[name].reshape(-1))
            if len(rows)
            else np.full(len(pool), 64)
        )
        idx = np.nonzero(d <= PHASH_THRESHOLD)[0]
        flagged.update(pool[i]["relpath"] for i in idx)
        flagged.update(r["relpath"] for r in pool if r["sha256"] in set(sha_hit))
        hits[name] = {
            "reference_images": len(rows),
            "sha256_hits": len(sha_hit),
            "phash_hits": len(idx),
            "phash_hit_examples": [
                {"relpath": pool[i]["relpath"], "dist": int(d[i])} for i in idx[:20]
            ],
            "min_distance_histogram_0_10": [int((d == k).sum()) for k in range(11)],
        }
    return hits, flagged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--dev-csv", type=Path, required=True)
    ap.add_argument("--color-root", type=Path, required=True)
    ap.add_argument("--train-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    refuse_forbidden(a.pool, a.dev_csv, a.color_root, a.train_zip, a.out, a.report)
    sv = _split_v1()

    pool, pool_fields = _read_csv_with_fields(a.pool)
    dev = read_csv(a.dev_csv)
    assert not any(r["split"] == "test" for r in dev), "dev CSV must not hold test rows"
    dev_paths = {r["relpath"] for r in dev}
    val = [r for r in dev if r["split"] == "val"]

    test_sup = []
    for cls in SPLIT_CLASSES:
        for p in sorted((a.color_root / cls).iterdir()):
            rel = f"{cls}/{p.name}"
            if p.suffix.lower() in IMAGE_EXT and rel not in dev_paths:
                test_sup.append({"relpath": rel, "sha256": sha256_file(p)})

    with zipfile.ZipFile(a.train_zip) as z:
        name = next(n for n in z.namelist() if n.endswith("manifest.csv"))
        pkg = list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))
    seen: set[str] = set()
    pkg_src = []
    for r in pkg:
        if r["source_relpath"] and r["source_relpath"] not in seen:
            seen.add(r["source_relpath"])
            pkg_src.append(
                {
                    "relpath": r["source_relpath"],
                    "sha256": r["source_sha256"],
                    "source_type": r["source_type"],
                }
            )
    real95 = [r for r in pkg_src if r["source_type"] == "ds16"]

    def d4(rel):
        return sv._compute_phash_d4(a.color_root / rel)

    pool_hash = {r["relpath"]: d4(r["relpath"])[0] for r in pool}
    refs = {
        "val": val,
        "test_superset": test_sup,
        "train_package_sources": pkg_src,
        "real_hand_labelled": real95,
    }
    ref_hashes = {
        k: np.array([d4(r["relpath"]) for r in v], dtype=np.uint64)
        for k, v in refs.items()
    }

    hits, flagged = check(pool, refs, pool_hash, ref_hashes, sv._hamming_min_against)
    clean = [r for r in pool if r["relpath"] not in flagged]
    clean_hits, clean_flagged = check(
        clean, refs, pool_hash, ref_hashes, sv._hamming_min_against
    )
    leaks_after = {k: v["sha256_hits"] + v["phash_hits"] for k, v in clean_hits.items()}
    assert not clean_flagged and not any(leaks_after.values()), (
        f"leak after cleaning: {leaks_after}"
    )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pool_fields)
        w.writeheader()
        w.writerows(clean)

    report = {
        "phash": "ADR-001 DCT pHash 64 bit, D4 8 variants on reference side, threshold <= 6",
        "pool_in": len(pool),
        "pool_out": len(clean),
        "dropped_near_dup_or_sha": len(flagged),
        "dropped_per_class": dict(
            sorted(Counter(r["class"] for r in pool if r["relpath"] in flagged).items())
        ),
        "test_superset_images": len(test_sup),
        "test_superset_note": "6 split-class images not in dev CSV = test 2,235 + 5 ADR-001 near-dup exclusions; full split file not read",
        "before_cleaning": hits,
        "after_cleaning_leaks": leaks_after,
        "unsplit_vs_test_superset_sha256": len(
            {r["sha256"] for r in pool if r["origin"] == "unsplit_class"}
            & {r["sha256"] for r in test_sup}
        ),
        "pool_in_sha256": sha256_file(a.pool),
        "pool_out_sha256": sha256_file(a.out),
        "dev_csv_sha256": sha256_file(a.dev_csv),
        "train_zip_sha256": sha256_file(a.train_zip),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "before_cleaning"},
            ensure_ascii=False,
            indent=2,
        )
    )
    for k, v in hits.items():
        print(
            k,
            v["reference_images"],
            "sha",
            v["sha256_hits"],
            "phash",
            v["phash_hits"],
            v["min_distance_histogram_0_10"],
        )


if __name__ == "__main__":
    main()

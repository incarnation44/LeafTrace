"""CCMT 정제: uv run python tools/data/clean_ccmt.py <raw_dir> <inv_csv> <out_clean_dir> <out_clean_csv>"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from tools.data.inventory import run_inventory


def clean_ccmt(
    raw_dir: str | Path,
    inventory_csv: str | Path,
    out_clean_dir: str | Path,
    out_clean_csv: str | Path,
) -> dict[str, object]:
    """Copy healthy, non-duplicate CCMT images into out_clean_dir and run clean inventory."""
    raw_root = Path(raw_dir)
    clean_root = Path(out_clean_dir)
    if clean_root.exists():
        shutil.rmtree(clean_root)
    clean_root.mkdir(parents=True, exist_ok=True)

    raw_total = 0
    removed_bad = 0
    removed_dup = 0
    per_class: Counter[str] = Counter()

    with Path(inventory_csv).open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            raw_total += 1
            if row["status"] != "ok":
                removed_bad += 1
                continue
            if row["dup_of"]:
                removed_dup += 1
                continue
            rel = Path(row["relpath"])
            src = raw_root / rel
            dst = clean_root / row["class"] / rel.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            per_class[row["class"]] += 1

    clean_stats = run_inventory(clean_root, out_clean_csv)
    summary: dict[str, object] = {
        "raw_total": raw_total,
        "removed_bad": removed_bad,
        "removed_dup": removed_dup,
        "clean_total": clean_stats["images"],
        "clean_bad": clean_stats["bad"],
        "clean_exact_dup": clean_stats["exact_dup"],
        "per_class": dict(sorted(per_class.items())),
    }
    return summary


def main(argv: list[str]) -> int:
    """Run CCMT cleaning CLI."""
    if len(argv) != 5:
        print(
            "Usage: uv run python tools/data/clean_ccmt.py "
            "<ccmt_raw_dir> <inventory_csv> <out_clean_dir> <out_clean_csv>",
            file=sys.stderr,
        )
        return 2
    summary = clean_ccmt(argv[1], argv[2], argv[3], argv[4])
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

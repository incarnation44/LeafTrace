"""Filter the v2 pseudo-label pool with the v1 canonical QC (Python rule pipeline).

Round 1 keeps only the 6 split classes that have a lesion definition in the
hand labels (5 diseases + healthy) and drops photos the v1 Smart Triage would
send back for a retake: no leaf found, MULTI_LEAF, or LEAF_TOUCHES_BORDER.

Usage:
  python tools/v2/pool_qc_filter.py --pool <pool_clean.csv> --color-root <ds01 color>
      --out <pool_qc.csv> --report <report.json>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from leaftrace.core.io import load_image_srgb
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from leaftrace.paths import FORBIDDEN_PATH_TOKENS

KEEP_CLASSES = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___healthy",
)
RETAKE_FLAGS = ("MULTI_LEAF", "LEAF_TOUCHES_BORDER")


def decide(cls: str, status: str, flags: tuple[str, ...]) -> str:
    """Return "keep" or the reason a pool row is dropped."""
    if cls not in KEEP_CLASSES:
        return "no_label_definition"
    if status != "ok":
        return f"status_{status}"
    for f in RETAKE_FLAGS:
        if f in flags:
            return f
    return "keep"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--color-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    for p in (a.pool, a.color_root, a.out, a.report):
        if any(t in str(p).replace("\\", "/").lower() for t in FORBIDDEN_PATH_TOKENS):
            raise SystemExit(f"refusing forbidden path: {p}")

    profile = load_profile()
    rows = list(csv.DictReader(a.pool.open(encoding="utf-8", newline="")))
    kept, reasons, flag_counts = [], Counter(), Counter()
    per_class = {}
    for r in rows:
        status, flags = "skipped", ()
        if r["class"] in KEEP_CLASSES:
            img = load_image_srgb(a.color_root / r["relpath"])
            res = analyze_rgb_array(img.rgb, profile, file_sha256=r["sha256"])
            status, flags = res.status, res.qc_flags
            flag_counts.update(flags)
        why = decide(r["class"], status, flags)
        reasons[why] += 1
        per_class.setdefault(r["class"], Counter())[why] += 1
        if why == "keep":
            kept.append({**r, "qc_flags": "|".join(flags)})

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0].keys(), "qc_flags"])
        w.writeheader()
        w.writerows(kept)
    report = {
        "rule": "keep 6 classes with a lesion definition; drop status!=ok, MULTI_LEAF, LEAF_TOUCHES_BORDER",
        "profile_params_hash": profile.params_hash,
        "pool_in": len(rows),
        "pool_out": len(kept),
        "reasons": dict(reasons),
        "per_class": {k: dict(v) for k, v in sorted(per_class.items())},
        "qc_flag_counts_checked_rows": dict(flag_counts),
        "pool_in_sha256": sha256_file(a.pool),
        "pool_out_sha256": sha256_file(a.out),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

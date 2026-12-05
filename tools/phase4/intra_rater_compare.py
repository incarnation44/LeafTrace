"""Recompute the same-10 comparison table (human 48 h relabel vs rule vs U-Net).

The table lives in ``docs/evidence/phase1/2026-12-04_intra_rater_48h/
intra_rater_report.json`` (``items`` and ``same10_comparison``). This script
rebuilds every number in it from the label masks and ONNX models so the table
can be checked on any machine.

Inputs (all relative to ``LEAFTRACE_WORK`` unless overridden):

* ``phase1/gimp_labeling/03_ds17_val_20``          round 1 labels + images
* ``phase1/gimp_labeling/04_ds17_relabel_10_48h``  round 2 blind relabel
* ONNX models listed in ``intra_rater_48h_models.csv``

Which round 2 file belongs to which round 1 file is fixed in
``intra_rater_48h_pairs.csv`` together with the SHA-256 of every image and
mask, so a changed label is reported instead of silently producing new numbers.

Rule and U-Net rows reuse the Gate C code path in ``eval_unet_gates`` (same
work size, same mask fitting, same ``evaluate_mask_pair``), measured against
the round 1 label.

This is the one tool that is meant to read the DS-17 val 20 and the 48 h
relabel; it still refuses sealed test data.

Usage::

    uv run python tools/phase4/intra_rater_compare.py
    uv run python tools/phase4/intra_rater_compare.py --skip-unet
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):  # direct `python tools/phase4/...` run: make `tools` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leaftrace.core.io import load_image_srgb
from leaftrace.core.pipeline import load_profile
from leaftrace.evalkit import (
    binary_dice,
    evaluate_mask_pair,
    lins_ccc,
    load_manual_mask_012,
)
from leaftrace.paths import is_sealed_path, repo_root, work_root
from tools.phase4.eval_unet_gates import _case_gt_ratio, _fit_mask, _rule_predictions

try:  # shared hashing module (helper consolidation); older trees keep it in ort_runner
    from leaftrace.hashing import sha256_file
except ImportError:  # pragma: no cover - removed once the shared module is on main
    from leaftrace.unet.ort_runner import _sha256_file as sha256_file

HERE = Path(__file__).resolve().parent
DEFAULT_PAIRS_CSV = HERE / "intra_rater_48h_pairs.csv"
DEFAULT_MODELS_CSV = HERE / "intra_rater_48h_models.csv"
DEFAULT_REFERENCE = (
    repo_root() / "docs" / "evidence" / "phase1" / "2026-12-04_intra_rater_48h"
    / "intra_rater_report.json"
)
LABEL_SUBDIR = Path("phase1") / "gimp_labeling"
HUMAN_METHOD = "human_48h_relabel"
SEALED_TOKENS = ("leaftrace_sealed", "test_manifest_pending_seal")

# Rounding used by the published report; the check compares at this precision.
SUMMARY_DIGITS = {
    "mean_leaf_dice": 4,
    "mean_lesion_dice": 4,
    "median_lesion_dice": 4,
    "ratio_mae_pp": 2,
    "ratio_ccc": 4,
}
ITEM_DIGITS = {
    "leaf_dice": 4,
    "lesion_dice": 4,
    "ratio1_pct": 2,
    "ratio2_pct": 2,
    "abs_diff_pp": 2,
    "signed_diff_pp": 2,
}
TOP_DIGITS = {
    "mean_leaf_dice": 4,
    "min_leaf_dice": 4,
    "mean_lesion_dice": 4,
    "median_lesion_dice": 4,
    "min_lesion_dice": 4,
    "ratio_mae_pp": 2,
    "ratio_max_diff_pp": 2,
    "ratio_ccc": 4,
}


def assert_not_sealed(path: str | Path) -> None:
    """Refuse sealed test data; DS-17 val and the relabel are allowed here."""
    norm = str(path).replace("\\", "/").lower()
    if any(token in norm for token in SEALED_TOKENS) or is_sealed_path(path):
        raise PermissionError(f"Access to sealed path is forbidden: {path}")


def read_pairs(path: Path) -> list[dict[str, str]]:
    """Load the round 1 / round 2 file map."""
    with path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError(f"{path} has no rows")
    names = [r["relabel_name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"{path} has duplicate relabel_name rows")
    return rows


def read_models(path: Path) -> list[dict[str, str]]:
    """Load the method -> ONNX model map."""
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def verify_hashes(rows: Sequence[dict[str, str]], label_root: Path) -> list[str]:
    """Return a list of hash mismatches for every image and mask in the map."""
    problems: list[str] = []
    for row in rows:
        checks = (
            (row["round1_image"], row["image_sha256"]),
            (row["round1_mask"], row["round1_mask_sha256"]),
            (row["round2_mask"], row["round2_mask_sha256"]),
        )
        for rel, expected in checks:
            path = label_root / rel
            assert_not_sealed(path)
            if not path.is_file():
                problems.append(f"missing: {path}")
                continue
            actual = sha256_file(path)
            if actual != expected:
                problems.append(f"sha256 mismatch: {path} ({actual[:16]} != {expected[:16]})")
    return problems


def human_item(row: dict[str, str], m1: np.ndarray, m2: np.ndarray) -> dict[str, Any]:
    """Per-image agreement between round 1 (m1) and round 2 (m2) {0,1,2} masks."""
    if m1.shape != m2.shape:
        raise ValueError(f"{row['relabel_name']}: mask shapes differ {m1.shape} vs {m2.shape}")
    r1 = _case_gt_ratio(m1)
    r2 = _case_gt_ratio(m2)
    return {
        "relabel_name": row["relabel_name"],
        "val_name": row["val_name"],
        "class": row["class"],
        "sha256_16": row["image_sha256"][:16],
        "leaf_dice": binary_dice(m2 >= 1, m1 >= 1),
        "lesion_dice": binary_dice(m2 == 2, m1 == 2),
        "ratio1_pct": r1,
        "ratio2_pct": r2,
        "abs_diff_pp": abs(r2 - r1),
        "signed_diff_pp": r2 - r1,
    }


def summarize(
    method: str,
    leaf_dices: Sequence[float],
    lesion_dices: Sequence[float],
    abs_errs: Sequence[float],
    ref_ratios: Sequence[float],
    pred_ratios: Sequence[float],
) -> dict[str, Any]:
    """One row of the same-10 table, rounded like the published report."""
    raw = {
        "mean_leaf_dice": statistics.fmean(leaf_dices),
        "mean_lesion_dice": statistics.fmean(lesion_dices),
        "median_lesion_dice": statistics.median(lesion_dices),
        "ratio_mae_pp": statistics.fmean(abs_errs),
        "ratio_ccc": lins_ccc(list(ref_ratios), list(pred_ratios)),
    }
    row: dict[str, Any] = {"method": method, "n": len(lesion_dices)}
    for key, digits in SUMMARY_DIGITS.items():
        row[key] = round(float(raw[key]), digits)
    return row


def method_case(
    key: str, leaf: np.ndarray, lesion: np.ndarray, gt_012: np.ndarray, status: str
) -> dict[str, Any]:
    """Score one predicted (leaf, lesion) pair against the round 1 label."""
    gt_fit = _fit_mask(gt_012, leaf.shape)
    ev = evaluate_mask_pair(leaf, lesion, gt_fit, status=status)
    return {
        "key": key,
        "status": status,
        "leaf_dice": ev.leaf_dice,
        "lesion_dice": ev.lesion_dice,
        "ratio_abs_err_pp": ev.ratio_abs_err_pp,
        "pred_ratio_pct": 0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct,
        "gt_ratio_pct": _case_gt_ratio(gt_012),
    }


def summarize_cases(method: str, cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Table row for rule / U-Net per-case results."""
    return summarize(
        method,
        [c["leaf_dice"] for c in cases],
        [c["lesion_dice"] for c in cases],
        [c["ratio_abs_err_pp"] for c in cases],
        [c["gt_ratio_pct"] for c in cases],
        [c["pred_ratio_pct"] for c in cases],
    )


def human_block(items: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Top-level agreement summary plus the human row of the table."""
    leaf = [i["leaf_dice"] for i in items]
    lesion = [i["lesion_dice"] for i in items]
    errs = [i["abs_diff_pp"] for i in items]
    r1 = [i["ratio1_pct"] for i in items]
    r2 = [i["ratio2_pct"] for i in items]
    raw = {
        "mean_leaf_dice": statistics.fmean(leaf),
        "min_leaf_dice": min(leaf),
        "mean_lesion_dice": statistics.fmean(lesion),
        "median_lesion_dice": statistics.median(lesion),
        "min_lesion_dice": min(lesion),
        "ratio_mae_pp": statistics.fmean(errs),
        "ratio_max_diff_pp": max(errs),
        "ratio_ccc": lins_ccc(r1, r2),
    }
    top = {key: round(float(raw[key]), d) for key, d in TOP_DIGITS.items()}
    return top, summarize(HUMAN_METHOD, leaf, lesion, errs, r1, r2)


def round_item(item: dict[str, Any]) -> dict[str, Any]:
    """Round a human item the same way as the published report."""
    out = dict(item)
    for key, digits in ITEM_DIGITS.items():
        out[key] = round(float(item[key]), digits)
    return out


def compare_to_reference(report: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    """List every field where the recomputed report differs from the reference."""
    diffs: list[str] = []
    for key in TOP_DIGITS:
        if key in reference and reference[key] != report.get(key):
            diffs.append(f"{key}: reference {reference[key]} != recomputed {report.get(key)}")

    ref_items = {i["relabel_name"]: i for i in reference.get("items", [])}
    for item in report.get("items", []):
        ref = ref_items.get(item["relabel_name"])
        if ref is None:
            diffs.append(f"items[{item['relabel_name']}]: not in reference")
            continue
        for key in ("val_name", "sha256_16", *ITEM_DIGITS):
            if ref.get(key) != item.get(key):
                diffs.append(
                    f"items[{item['relabel_name']}].{key}: reference {ref.get(key)} "
                    f"!= recomputed {item.get(key)}"
                )

    ref_rows = {r["method"]: r for r in reference.get("same10_comparison", [])}
    for row in report.get("same10_comparison", []):
        ref = ref_rows.get(row["method"])
        if ref is None:
            diffs.append(f"same10_comparison[{row['method']}]: not in reference")
            continue
        for key in ("n", *SUMMARY_DIGITS):
            if ref.get(key) != row.get(key):
                diffs.append(
                    f"same10_comparison[{row['method']}].{key}: reference {ref.get(key)} "
                    f"!= recomputed {row.get(key)}"
                )
    return diffs


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    """Render the comparison table in the same layout as the evidence report."""
    lines = [
        "# 48시간 재라벨 동일 10장 공정 비교 (재계산)",
        "",
        f"- 생성: {report['ts_utc']}",
        f"- 파일 대응표: `{report['inputs']['pairs_csv']}`",
        f"- 규칙 프로필: {report['inputs']['profile']}",
        "",
        "| 방법 (동일 n=10) | 잎 Dice | 병반 평균 Dice | 병반 중앙값 Dice | 면적비 MAE(pp) | Lin's CCC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["same10_comparison"]:
        lines.append(
            f"| {row['method']} | {row['mean_leaf_dice']:.4f} | {row['mean_lesion_dice']:.4f} | "
            f"{row['median_lesion_dice']:.4f} | {row['ratio_mae_pp']:.2f} | {row['ratio_ccc']:.4f} |"
        )
    check = report.get("reference_check")
    if check is not None:
        lines += ["", f"- 기준 보고서 대조: {'일치' if not check['diffs'] else '불일치'}"]
        lines += [f"  - {d}" for d in check["diffs"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", default=None, help="work folder (default: LEAFTRACE_WORK)")
    parser.add_argument("--pairs-csv", default=str(DEFAULT_PAIRS_CSV))
    parser.add_argument("--models-csv", default=str(DEFAULT_MODELS_CSV))
    parser.add_argument("--profile", default=None, help="rule profile JSON (default tomato_v1)")
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE),
                        help="published report to compare against ('' to skip)")
    parser.add_argument("--out-json", default=None,
                        help="default: <work>/phase1/intra_rater_48h/intra_rater_recomputed.json")
    parser.add_argument("--skip-unet", action="store_true", help="human and rule rows only")
    parser.add_argument("--threads", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work = Path(args.work) if args.work else work_root()
    label_root = work / LABEL_SUBDIR
    pairs_csv = Path(args.pairs_csv)
    out_json = (
        Path(args.out_json) if args.out_json
        else work / "phase1" / "intra_rater_48h" / "intra_rater_recomputed.json"
    )
    for path in (work, label_root, out_json):
        assert_not_sealed(path)

    pairs = read_pairs(pairs_csv)
    problems = verify_hashes(pairs, label_root)
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        print(f"{len(problems)} input file(s) differ from {pairs_csv}", file=sys.stderr)
        return 2

    profile = load_profile(args.profile)
    runners: list[tuple[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    if not args.skip_unet:
        from leaftrace.unet import UnetOnnxRunner

        for spec in read_models(Path(args.models_csv)):
            model_path = work / spec["model_relpath"]
            assert_not_sealed(model_path)
            if not model_path.is_file():
                print(f"missing model: {model_path}", file=sys.stderr)
                return 2
            sha = sha256_file(model_path)
            if sha != spec["sha256"]:
                print(f"model sha256 mismatch: {model_path} ({sha[:16]})", file=sys.stderr)
                return 2
            runners.append(
                (spec["method"], UnetOnnxRunner(model_path, profile, intra_op_num_threads=args.threads))
            )
            model_info.append({"method": spec["method"], "path": spec["model_relpath"], "sha256": sha})

    items: list[dict[str, Any]] = []
    rule_cases: list[dict[str, Any]] = []
    unet_cases: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in runners}
    for row in pairs:
        m1 = load_manual_mask_012(label_root / row["round1_mask"])
        m2 = load_manual_mask_012(label_root / row["round2_mask"])
        items.append(human_item(row, m1, m2))

        rgb = load_image_srgb(label_root / row["round1_image"]).rgb
        rule_out = _rule_predictions(rgb, profile)
        # Newer Gate C code also returns the quantify_masks status (4th item).
        rule_status = str(rule_out[3]) if len(rule_out) > 3 else "ok"
        rule_cases.append(method_case(row["val_name"], rule_out[0], rule_out[1], m1, rule_status))
        for name, runner in runners:
            result, (_work_rgb, leaf_u, lesion_u) = runner.analyze_with_masks(
                rgb, file_path=row["val_name"], leaf_id=row["leaf_id"]
            )
            unet_cases[name].append(method_case(row["val_name"], leaf_u, lesion_u, m1, result.status))

    top, human_row = human_block(items)
    rule_method = f"python_rule ({profile.version})"
    table = [human_row, summarize_cases(rule_method, rule_cases)]
    table += [summarize_cases(name, cases) for name, cases in unet_cases.items()]

    report: dict[str, Any] = {
        "experiment": "intra_rater_same10_recompute",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": {
            "pairs_csv": pairs_csv.name,
            "label_root": "<LEAFTRACE_WORK>/" + LABEL_SUBDIR.as_posix(),
            "profile": f"{profile.version} ({profile.params_hash})",
            "models": model_info,
        },
        "n": len(items),
        **top,
        "items": [round_item(i) for i in items],
        "same10_comparison": table,
        "per_case": {
            rule_method: rule_cases,
            **unet_cases,
        },
    }

    exit_code = 0
    if args.reference:
        ref_path = Path(args.reference)
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
        diffs = compare_to_reference(report, reference)
        report["reference_check"] = {"reference": ref_path.name, "diffs": diffs}
        exit_code = 1 if diffs else 0

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(out_json.with_suffix(".md"), report)

    for row in table:
        print(
            f"{row['method']:<26} leaf {row['mean_leaf_dice']:.4f}  lesion {row['mean_lesion_dice']:.4f}"
            f"  median {row['median_lesion_dice']:.4f}  MAE {row['ratio_mae_pp']:.2f}"
            f"  CCC {row['ratio_ccc']:.4f}"
        )
    if "reference_check" in report:
        diffs = report["reference_check"]["diffs"]
        print("reference check:", "MATCH" if not diffs else f"{len(diffs)} DIFF(S)")
        for d in diffs:
            print("  " + d)
    print(f"wrote {out_json}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

"""LeafTrace Phase 4 local gate evaluation (Gate C) and CPU INT8 benchmark CLI.

Modes
-----
``gate-c``
    Evaluate a local ``.onnx`` U-Net on the DS-17 ``val`` 20 images plus 100
    healthy ``val`` leaves from ``split_v1_dev.csv`` (same protocol as
    ``tools/eval_phase3.py``) and compare it side by side with the frozen
    ``python_rule`` engine and the ``always_zero`` / ``fixed_mean`` /
    ``a_star_otsu`` baselines using paired cluster bootstrap 95% CIs.

``bench-quant``
    Benchmark one or two ONNX models (FP32 and optional INT8) on this CPU and
    write a latency/size table.

Sealed test artifacts are never read: every path passes ``_assert_safe_path``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import socket
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leaftrace.constants import KPI, SEED, WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.pipeline import load_profile
from leaftrace.core.quantify import quantify_masks
from leaftrace.core.types import RuleProfile
from leaftrace.evalkit import (
    a_star_otsu_lesion,
    always_zero_ratio,
    cluster_bootstrap_ci,
    defined_lesion_dice,
    evaluate_mask_pair,
    fixed_mean_ratio,
    four_tier_verdict,
    lins_ccc,
    load_manual_mask_012,
    paired_cluster_bootstrap_diff,
    paired_defined_lesion_dice,
    wilson_ci,
)
from leaftrace.paths import assert_safe_path as _assert_safe_path
from leaftrace.paths import data_root, work_root
from leaftrace.unet import UnetOnnxRunner, preprocess_unet_rgb

DEFAULT_DS17_VAL_DIR = work_root() / "phase1" / "gimp_labeling" / "03_ds17_val_20"
# fixed_mean baseline constant comes from training labels only (DS-16 manual masks),
# never from the validation set it is scored on.
DEFAULT_TRAIN_LABEL_DIR = work_root() / "phase1" / "gimp_labeling" / "02_ds16_train_20"
DEFAULT_SPLIT_DEV_CSV = work_root() / "phase1" / "split_v1_dev.csv"
DEFAULT_PV_COLOR_DIR = data_root() / "raw" / "ds01_plantvillage" / "color"
DEFAULT_GATE_C_OUT = work_root() / "phase4" / "gate_c_report.json"
DEFAULT_BENCH_OUT = work_root() / "phase4" / "bench_quant.json"
DEFAULT_HEALTHY_LIMIT = 100
UNET_INPUT_SIZE = 256
BASELINE_NAMES = ("always_zero", "fixed_mean", "a_star_otsu")
HEALTHY_FP_MAX = float(KPI["healthy_fp_max"])
HEALTHY_FP_RATIO_CUTOFF_PCT = 1.0


def _round_ci(triple: tuple[float, float, float], digits: int = 4) -> dict[str, float]:
    return {
        "point": round(triple[0], digits),
        "ci_lo": round(triple[1], digits),
        "ci_hi": round(triple[2], digits),
    }


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def gate_c_verdict(
    unet_lesion_dice: float,
    *,
    healthy_fp_rate: float | None = None,
    rule_lesion_dice: float | None = None,
) -> dict[str, object]:
    """Return the Gate C pass flag plus diagnostic flags for soft failures."""
    flags: list[str] = []
    if healthy_fp_rate is not None and healthy_fp_rate > HEALTHY_FP_MAX:
        flags.append("HEALTHY_FP_ABOVE_5PCT")
    if rule_lesion_dice is not None and unet_lesion_dice <= rule_lesion_dice:
        flags.append("NOT_BETTER_THAN_PYTHON_RULE")
    return {
        "passed": bool(unet_lesion_dice > 0.0),
        "unet_lesion_dice": round(float(unet_lesion_dice), 4),
        "healthy_fp_rate": None if healthy_fp_rate is None else round(float(healthy_fp_rate), 4),
        "rule_lesion_dice": None if rule_lesion_dice is None else round(float(rule_lesion_dice), 4),
        "healthy_fp_max": HEALTHY_FP_MAX,
        "diagnostic_flags": flags,
    }


def summarize_method(
    lesion_dices: list[float | None],
    ratio_errs: list[float],
    gt_ratios: list[float],
    pred_ratios: list[float],
    group_ids: list[str],
    *,
    n_resamples: int = 2000,
    seed: int = SEED,
) -> dict[str, object]:
    """Aggregate one method's per-image metrics into bootstrap CIs and verdicts.

    ``None`` lesion Dice entries (ground truth without lesion pixels) are left
    out of the Dice CI only; ratio MAE and CCC still use every image.
    """
    if not lesion_dices:
        raise ValueError("lesion_dices must not be empty")
    dice_vals, dice_groups = defined_lesion_dice(lesion_dices, group_ids)
    if not dice_vals:
        raise ValueError("no image has ground-truth lesion pixels; lesion Dice is undefined")
    dice_ci = cluster_bootstrap_ci(dice_vals, dice_groups, n_resamples=n_resamples, seed=seed)
    mae_ci = cluster_bootstrap_ci(ratio_errs, group_ids, n_resamples=n_resamples, seed=seed)
    return {
        "lesion_dice": _round_ci(dice_ci),
        "lesion_dice_verdict": four_tier_verdict(
            dice_ci[1], dice_ci[2], KPI["lesion_dice_min"], higher_is_better=True, point=dice_ci[0]
        ),
        "ratio_mae_pp": _round_ci(mae_ci),
        "ratio_mae_verdict": four_tier_verdict(
            mae_ci[1], mae_ci[2], KPI["ratio_mae_max_pp"], higher_is_better=False, point=mae_ci[0]
        ),
        "lins_ccc": round(lins_ccc(gt_ratios, pred_ratios), 4),
        "lesion_dice_n": len(dice_vals),
    }


def _load_val_cases(val_dir: Path) -> list[dict[str, object]]:
    """Load DS-17 validation images plus their {0, 1, 2} manual masks."""
    _assert_safe_path(val_dir)
    mapping_path = val_dir / "mapping.csv"
    with mapping_path.open(newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if any((r.get("split") or "").strip().lower() == "test" for r in rows):
        raise AssertionError(f"{mapping_path} must never contain test split rows")

    cases: list[dict[str, object]] = []
    for row in rows:
        mask_path = val_dir / "masks" / row["expected_mask"]
        image_path = val_dir / "images" / row["work_image"]
        _assert_safe_path(mask_path)
        _assert_safe_path(image_path)
        if not (mask_path.is_file() and image_path.is_file()):
            continue
        loaded = load_image_srgb(image_path)
        cases.append(
            {
                "key": row.get("work_image", image_path.name),
                "leaf_id": row.get("leaf_id") or row.get("work_image") or image_path.name,
                "rgb": loaded.rgb,
                "gt_012": load_manual_mask_012(mask_path),
            }
        )
    return cases


def _fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize a label map to a target (h, w) shape."""
    if mask.shape == shape:
        return mask
    return cv2.resize(
        np.ascontiguousarray(mask.astype(np.uint8)),
        (int(shape[1]), int(shape[0])),
        interpolation=cv2.INTER_NEAREST,
    )


def _rule_predictions(
    rgb: np.ndarray, profile: RuleProfile
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Run the frozen rule engine on an image and return (leaf, lesion, lab, status).

    ``status`` comes from ``quantify_masks`` exactly like ``tools/eval_phase3.py``
    so a rule run with too little leaf counts as a failure, the same way a
    U-Net run with a non-ok status does.
    """
    src = np.asarray(rgb)
    src_h, src_w = src.shape[:2]
    tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
    work = resize_area_int(src, tw, th) if (tw, th) != (src_w, src_h) else src
    lab = rgb_to_lab(work)
    leaf_seg = segment_leaf(work, lab, method="border_mad16")
    lesion = detect_lesions(lab, leaf_seg.mask, profile)
    quant = quantify_masks(leaf_seg.mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
    return leaf_seg.mask, lesion.mask_mid, lab, quant.status


def _case_gt_ratio(gt_012: np.ndarray) -> float:
    """Ground-truth lesion area percentage of a {0, 1, 2} mask."""
    gt = np.asarray(gt_012, dtype=np.uint8)
    leaf_px = int(np.sum(gt >= 1))
    if leaf_px == 0:
        return 0.0
    return 100.0 * float(np.sum(gt == 2)) / float(leaf_px)


def train_mean_lesion_ratio(label_dir: Path) -> tuple[float, int]:
    """Mean ground-truth lesion % over the split=train manual masks in ``label_dir``.

    Used as the ``fixed_mean`` baseline constant so that baseline does not peek at
    the validation labels it is evaluated on.
    """
    _assert_safe_path(label_dir)
    raw_norm = str(label_dir).replace("\\", "/").lower()
    abs_norm = os.path.normpath(os.path.abspath(str(label_dir))).replace("\\", "/").lower()
    if "ds17" in raw_norm or "ds17" in abs_norm:
        raise PermissionError(f"fixed_mean must come from training labels, not {label_dir}")
    mapping_path = label_dir / "mapping.csv"
    with mapping_path.open(newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    ratios: list[float] = []
    for row in rows:
        if (row.get("split") or "").strip() != "train":
            raise AssertionError(
                f"{mapping_path} row {row.get('index')} is not split=train; "
                "fixed_mean needs training labels only"
            )
        mask_path = label_dir / "masks" / row["expected_mask"]
        _assert_safe_path(mask_path)
        ratios.append(_case_gt_ratio(load_manual_mask_012(mask_path)))
    if not ratios:
        raise RuntimeError(f"No training masks listed in {mapping_path}")
    return float(np.mean(ratios)), len(ratios)


def _eval_case_metrics(
    runner: UnetOnnxRunner,
    cases: list[dict[str, Any]],
    profile: RuleProfile,
    n_resamples: int,
    *,
    mean_ratio_ref: float,
) -> dict[str, Any]:
    """One pass over the cases: U-Net, python_rule and the three baselines.

    ``mean_ratio_ref`` is the fixed_mean baseline constant; pass the training-set
    mean (``train_mean_lesion_ratio``), not the mean of ``cases``.
    """
    groups = [str(c["leaf_id"]) for c in cases]
    gt_ratios = [_case_gt_ratio(c["gt_012"]) for c in cases]

    unet: dict[str, list[Any]] = {
        "dice": [],
        "err": [],
        "pred": [],
        "leaf_dice": [],
        "gt_leaf_dice": [],
        "gt": [],
    }
    rule: dict[str, list[Any]] = {"dice": [], "err": [], "pred": [], "gt": []}
    base: dict[str, dict[str, list[Any]]] = {
        name: {"dice": [], "err": [], "pred": []} for name in BASELINE_NAMES
    }
    per_case: list[dict[str, Any]] = []

    for case, gt_ratio in zip(cases, gt_ratios, strict=True):
        rgb = case["rgb"]
        gt = case["gt_012"]
        assert isinstance(rgb, np.ndarray) and isinstance(gt, np.ndarray)

        result, (work_rgb, leaf_unet, lesion_unet) = runner.analyze_with_masks(
            rgb, file_path=str(case["key"]), leaf_id=str(case["leaf_id"])
        )
        gt_fit = _fit_mask(gt, leaf_unet.shape)
        ev = evaluate_mask_pair(leaf_unet, lesion_unet, gt_fit, status=result.status)
        ev_inj = evaluate_mask_pair(
            gt_fit >= 1, lesion_unet, gt_fit, status="ok", gt_leaf_injected=True
        )
        unet["dice"].append(ev.lesion_dice)
        unet["err"].append(ev.ratio_abs_err_pp)
        unet["pred"].append(0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct)
        unet["leaf_dice"].append(ev.leaf_dice)
        unet["gt_leaf_dice"].append(ev_inj.lesion_dice)
        unet["gt"].append(ev.gt_ratio_pct)

        leaf_rule, lesion_rule, _, rule_status = _rule_predictions(rgb, profile)
        gt_rule = _fit_mask(gt, leaf_rule.shape)
        ev_rule = evaluate_mask_pair(leaf_rule, lesion_rule, gt_rule, status=rule_status)
        rule["dice"].append(ev_rule.lesion_dice)
        rule["err"].append(ev_rule.ratio_abs_err_pp)
        rule["pred"].append(0.0 if ev_rule.pred_ratio_pct is None else ev_rule.pred_ratio_pct)
        rule["gt"].append(ev_rule.gt_ratio_pct)

        lab_unet = rgb_to_lab(work_rgb)
        baseline_preds = {
            "always_zero": always_zero_ratio(leaf_unet),
            "fixed_mean": fixed_mean_ratio(leaf_unet, mean_ratio_ref),
            "a_star_otsu": a_star_otsu_lesion(lab_unet, leaf_unet),
        }
        for name, pred in baseline_preds.items():
            ev_b = evaluate_mask_pair(leaf_unet, pred.lesion_mask, gt_fit, status="ok")
            base[name]["dice"].append(ev_b.lesion_dice)
            # Same-resolution ground truth as the U-Net row (gt_fit), not the
            # original-resolution ratio, so the MAE columns are comparable.
            base[name]["err"].append(abs(float(pred.ratio_pct) - ev_b.gt_ratio_pct))
            base[name]["pred"].append(float(pred.ratio_pct))

        per_case.append(
            {
                "key": str(case["key"]),
                "status": result.status,
                "lesion_dice_auto_leaf": _round_opt(ev.lesion_dice),
                "lesion_dice_gt_leaf": _round_opt(ev_inj.lesion_dice),
                "leaf_dice": round(ev.leaf_dice, 4),
                "ratio_abs_err_pp": round(ev.ratio_abs_err_pp, 4),
                "pred_ratio_pct": None if ev.pred_ratio_pct is None else round(ev.pred_ratio_pct, 4),
                "gt_ratio_pct": round(gt_ratio, 4),
                "gt_ratio_pct_unet_res": round(ev.gt_ratio_pct, 4),
                "rule_status": rule_status,
            }
        )

    unet_summary = summarize_method(
        unet["dice"], unet["err"], unet["gt"], unet["pred"], groups, n_resamples=n_resamples
    )
    inj_vals, inj_groups = defined_lesion_dice(unet["gt_leaf_dice"], groups)
    unet_summary["lesion_dice_gt_leaf"] = _round_ci(
        cluster_bootstrap_ci(inj_vals, inj_groups, n_resamples=n_resamples, seed=SEED)
    )
    unet_summary["leaf_dice"] = _round_ci(
        cluster_bootstrap_ci(unet["leaf_dice"], groups, n_resamples=n_resamples, seed=SEED)
    )
    unet_summary["per_case"] = per_case

    comparison: dict[str, Any] = {
        "python_rule": summarize_method(
            rule["dice"], rule["err"], rule["gt"], rule["pred"], groups, n_resamples=n_resamples
        ),
        "python_rule_failed_count": sum(1 for c in per_case if c["rule_status"] != "ok"),
        "fixed_mean_ratio_used": round(mean_ratio_ref, 4),
    }
    for name in BASELINE_NAMES:
        comparison[name] = summarize_method(
            base[name]["dice"],
            base[name]["err"],
            unet["gt"],
            base[name]["pred"],
            groups,
            n_resamples=n_resamples,
        )

    paired: dict[str, Any] = {}
    others: dict[str, list[float | None]] = {"python_rule": rule["dice"]}
    for name in BASELINE_NAMES:
        others[name] = base[name]["dice"]
    for name, dices in others.items():
        a_vals, b_vals, pair_groups = paired_defined_lesion_dice(unet["dice"], dices, groups)
        if not a_vals:
            raise ValueError(f"no case has a defined lesion Dice for both unet and {name}")
        paired[f"unet_minus_{name}_dice"] = _round_ci(
            paired_cluster_bootstrap_diff(
                a_vals, b_vals, pair_groups, n_resamples=n_resamples, seed=SEED
            )
        )

    return {"unet": unet_summary, "comparison": comparison, "paired_diffs": paired}


def _unet_case_dice(
    runner: UnetOnnxRunner, cases: list[dict[str, Any]]
) -> list[float | None]:
    """Per-case lesion Dice (auto leaf) of one U-Net, in ``cases`` order.

    ``None`` marks a case where Dice is undefined (no lesion pixels in GT).
    """
    dices: list[float | None] = []
    for case in cases:
        rgb = case["rgb"]
        gt = case["gt_012"]
        assert isinstance(rgb, np.ndarray) and isinstance(gt, np.ndarray)
        result, (_, leaf, lesion) = runner.analyze_with_masks(
            rgb, file_path=str(case["key"]), leaf_id=str(case["leaf_id"])
        )
        ev = evaluate_mask_pair(leaf, lesion, _fit_mask(gt, leaf.shape), status=result.status)
        dices.append(ev.lesion_dice)
    return dices


def baseline_model_diff(
    unet_dice: list[float | None],
    baseline_dice: list[float | None],
    groups: list[str],
    *,
    n_resamples: int,
) -> dict[str, float]:
    """Paired cluster-bootstrap CI of ``unet - baseline`` lesion Dice on the same cases.

    Cases where either model has an undefined Dice (None) are dropped before pairing.
    """
    a_vals, b_vals, pair_groups = paired_defined_lesion_dice(unet_dice, baseline_dice, groups)
    if not a_vals:
        raise ValueError("no case has a defined lesion Dice for both models")
    return _round_ci(
        paired_cluster_bootstrap_diff(
            a_vals, b_vals, pair_groups, n_resamples=n_resamples, seed=SEED
        )
    )


def build_baseline_block(
    file_name: str,
    sha256: str,
    unet_dice: list[float | None],
    baseline_dice: list[float | None],
    groups: list[str],
    *,
    n_resamples: int,
) -> dict[str, Any]:
    """Report block for ``--baseline-model``; undefined (no-lesion) Dice cases are skipped."""
    base_defined, _ = defined_lesion_dice(baseline_dice, groups)
    return {
        "file": file_name,
        "sha256": sha256,
        "lesion_dice_mean": _round_opt(float(np.mean(base_defined)) if base_defined else None),
        "lesion_dice_n": len(base_defined),
        "unet_minus_baseline_dice": baseline_model_diff(
            unet_dice, baseline_dice, groups, n_resamples=n_resamples
        ),
        "per_case_baseline_dice": [_round_opt(v) for v in baseline_dice],
    }


def _load_healthy_paths(split_csv: Path, pv_dir: Path, limit: int) -> list[Path]:
    """Select deterministic val healthy leaves exactly like the Phase 3 protocol."""
    _assert_safe_path(split_csv)
    _assert_safe_path(pv_dir)
    if limit <= 0 or not split_csv.is_file() or not pv_dir.is_dir():
        return []
    with split_csv.open(newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if any((r.get("split") or "").strip().lower() == "test" for r in rows):
        raise AssertionError(f"{split_csv} must never contain test split rows")
    healthy = sorted(
        [r for r in rows if r.get("split") == "val" and r.get("class") == "Tomato___healthy"],
        key=lambda r: r["relpath"],
    )
    rng = random.Random(SEED)
    rng.shuffle(healthy)
    paths = [pv_dir / r["relpath"] for r in healthy[:limit]]
    for path in paths:
        _assert_safe_path(path)
    return paths


def _eval_healthy_fp(runner: UnetOnnxRunner, paths: list[Path]) -> dict[str, Any]:
    """Count healthy false positives (ratio > 1.0% or failed prediction)."""
    n = len(paths)
    if n == 0:
        return {"n": 0, "fp_count": 0, "failed_count": 0, "fp_rate": None, "verdict": None}
    fp_count = 0
    failed_count = 0
    for path in paths:
        result = runner.analyze_image(path, display_path=path.name)
        if result.status != "ok" or result.ratio_pct is None:
            # Failure-in-denominator (LeafTrace §7-1): a failed prediction counts
            # as both a failure and a false positive so it cannot be hidden.
            failed_count += 1
            fp_count += 1
        elif float(result.ratio_pct) > HEALTHY_FP_RATIO_CUTOFF_PCT:
            fp_count += 1
    rate, lo, hi = wilson_ci(fp_count, n)
    verdict = four_tier_verdict(
        lo, hi, HEALTHY_FP_MAX, higher_is_better=False, point=rate
    )
    return {
        "n": n,
        "fp_count": fp_count,
        "failed_count": failed_count,
        "fp_rate": _round_ci((rate, lo, hi), digits=4),
        "verdict": verdict,
    }


def _load_manifest_selection(model_path: Path) -> dict[str, Any] | None:
    """Return checkpoint-selection metadata from a ``MODEL_MANIFEST*.json`` beside the model.

    The manifest whose ``model`` field names this ONNX file wins; otherwise
    ``MODEL_MANIFEST.json`` is used. Missing, unreadable or older manifests
    without a ``selection`` block return ``None`` so Gate C never fails on them.
    """
    folder = Path(model_path).parent
    try:
        candidates = sorted(folder.glob("MODEL_MANIFEST*.json"))
    except OSError:
        return None
    chosen: dict[str, Any] | None = None
    fallback: dict[str, Any] | None = None
    for path in candidates:
        _assert_safe_path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("model") == Path(model_path).name:
            chosen = data
            break
        if path.name == "MODEL_MANIFEST.json":
            fallback = data
    manifest = chosen or fallback
    if manifest is None:
        return None
    selection = manifest.get("selection")
    if not isinstance(selection, dict):
        return None
    checkpoint = manifest.get("checkpoint")
    return {
        "manifest_model": manifest.get("model"),
        "manifest_sha256": manifest.get("sha256"),
        "checkpoint": checkpoint if isinstance(checkpoint, dict) else None,
        **selection,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    """Render a compact Markdown comparison table next to the JSON report."""
    lines = [
        "# LeafTrace Phase 4 Gate C report",
        "",
        f"- generated: {report['ts_utc']}",
        f"- model: {report['model']['file']} (`{report['model']['sha256'][:16]}`)",
        f"- val cases: {report['val_cases']}, healthy leaves: {report['healthy_val_count']}",
        "",
        "| method | lesion Dice (point) | 95% CI | MAE pp | CCC |",
        "| --- | --- | --- | --- | --- |",
    ]
    rows: list[tuple[str, dict[str, object]]] = [("unet", report["unet"])]  # type: ignore[list-item]
    for name, block in report["comparison"].items():
        if isinstance(block, dict) and "lesion_dice" in block:
            rows.append((name, block))
    for name, block in rows:
        dice = block["lesion_dice"]
        mae = block["ratio_mae_pp"]
        lines.append(
            f"| {name} | {dice['point']} | [{dice['ci_lo']}, {dice['ci_hi']}] | "
            f"{mae['point']} | {block['lins_ccc']} |"
        )
    healthy = report["unet"].get("healthy_fp") or {}
    baseline = report.get("baseline_model")
    if isinstance(baseline, dict):
        diff = baseline["unet_minus_baseline_dice"]
        lines += [
            "",
            (
                f"- vs baseline {baseline['file']} (`{baseline['sha256'][:16]}`, "
                f"Dice {baseline['lesion_dice_mean']}): paired Dice diff "
                f"{diff['point']} [{diff['ci_lo']}, {diff['ci_hi']}]"
            ),
        ]
    lines += [
        "",
        f"- healthy FP rate: {healthy.get('fp_rate')} (max {HEALTHY_FP_MAX})",
        (
            f"- Gate C passed: {report['verdict']['passed']} "
            f"flags={report['verdict']['diagnostic_flags']}"
        ),
        "",
    ]
    selection = report.get("selection")
    if isinstance(selection, dict):
        lines += [
            (
                f"- checkpoint selection: metric={selection.get('metric')} "
                f"best_epoch={selection.get('best_epoch')} real_n={selection.get('real_n')} "
                f"real Dice={selection.get('best_real_lesion_dice')} "
                f"devval Dice={selection.get('best_devval_lesion_dice')} "
                f"devval healthy FP={selection.get('devval_healthy_fp_rate')}"
            ),
            f"- manifest sha256 matches model: {selection.get('manifest_sha_match')}",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_gate_c(args: argparse.Namespace) -> int:
    """Execute Gate C on the DS-17 val 20 plus 100 healthy val leaves."""
    val_dir = Path(args.val_dir)
    out_json = Path(args.out_json)
    _assert_safe_path(val_dir)
    _assert_safe_path(out_json)
    _assert_safe_path(args.model)
    if args.profile:
        _assert_safe_path(args.profile)
    baseline_model = getattr(args, "baseline_model", None)
    if baseline_model:
        _assert_safe_path(baseline_model)

    profile = load_profile(args.profile)
    cases = _load_val_cases(val_dir)
    if not cases:
        raise RuntimeError(f"No labelled validation cases found in {val_dir}")

    runner = UnetOnnxRunner(args.model, profile, intra_op_num_threads=args.threads)
    if args.baseline_mean_ratio is not None:
        mean_ratio_ref = float(args.baseline_mean_ratio)
        mean_ratio_source = {"source": "cli", "value": mean_ratio_ref}
    else:
        train_dir = Path(args.train_label_dir)
        mean_ratio_ref, n_train = train_mean_lesion_ratio(train_dir)
        mean_ratio_source = {"source": "train_labels", "dir": train_dir.name, "n": n_train}
    metrics = _eval_case_metrics(
        runner, cases, profile, args.n_resamples, mean_ratio_ref=mean_ratio_ref
    )
    metrics["comparison"]["fixed_mean_ratio_source"] = mean_ratio_source
    unet_summary = metrics["unet"]
    comparison = metrics["comparison"]

    healthy_paths = _load_healthy_paths(
        Path(args.split_csv), Path(args.pv_dir), args.healthy_limit
    )
    healthy = _eval_healthy_fp(runner, healthy_paths)
    unet_summary["healthy_fp"] = healthy

    baseline_block: dict[str, Any] | None = None
    if baseline_model:
        base_runner = UnetOnnxRunner(
            baseline_model, profile, intra_op_num_threads=args.threads
        )
        base_dice = _unet_case_dice(base_runner, cases)
        exact_unet = _unet_case_dice(runner, cases)
        groups = [str(c["leaf_id"]) for c in cases]
        baseline_block = build_baseline_block(
            base_runner.model_path.name,
            base_runner.model_sha,
            exact_unet,
            base_dice,
            groups,
            n_resamples=args.n_resamples,
        )
        metrics["paired_diffs"]["unet_minus_baseline_model_dice"] = baseline_block[
            "unet_minus_baseline_dice"
        ]

    rule_point = comparison["python_rule"]["lesion_dice"]["point"]
    healthy_point = healthy["fp_rate"]["point"] if healthy.get("fp_rate") else None
    verdict = gate_c_verdict(
        unet_summary["lesion_dice"]["point"],
        healthy_fp_rate=healthy_point,
        rule_lesion_dice=rule_point,
    )

    report: dict[str, Any] = {
        "experiment": "gate_c",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python_version": sys.version.split()[0],
        },
        "model": {
            "file": runner.model_path.name,
            "sha256": runner.model_sha,
            "size_bytes": runner.model_path.stat().st_size if runner.model_path.is_file() else 0,
        },
        "profile": {
            "version": profile.version,
            "params_hash": profile.params_hash,
            "q_index": profile.q_index,
        },
        "val_cases": len(cases),
        "healthy_val_count": healthy.get("n", 0),
        "unet": unet_summary,
        "comparison": comparison,
        "paired_diffs": metrics["paired_diffs"],
        "verdict": verdict,
    }
    if baseline_block is not None:
        report["baseline_model"] = baseline_block
    selection = _load_manifest_selection(runner.model_path)
    if selection is not None:
        selection["manifest_sha_match"] = selection.get("manifest_sha256") == runner.model_sha
        report["selection"] = selection

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path = out_json.with_suffix(".md")
    _write_markdown(md_path, report)

    print(
        json.dumps(
            {
                "out_json": str(out_json),
                "out_md": str(md_path),
                "val_cases": len(cases),
                "unet_lesion_dice": unet_summary["lesion_dice"],
                "rule_lesion_dice": comparison["python_rule"]["lesion_dice"],
                "healthy_fp": healthy.get("fp_rate"),
                "verdict": verdict,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _peak_rss_mb() -> float | None:
    """Return current RSS in MB when psutil is available, else None."""
    try:
        import psutil
    except ImportError:
        return None
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _bench_model(
    tag: str, model_path: Path, feed: np.ndarray, warmup: int, repeats: int
) -> dict[str, object]:
    """Benchmark one ONNX model on the CPU execution provider."""
    import onnxruntime as ort

    _assert_safe_path(model_path)
    so = ort.SessionOptions()
    session = ort.InferenceSession(
        str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    for _ in range(max(0, warmup)):
        session.run([output_name], {input_name: feed})

    rss_before = _peak_rss_mb()
    latencies: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: feed})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    rss_after = _peak_rss_mb()

    arr = np.asarray(latencies, dtype=np.float64)
    size_bytes = model_path.stat().st_size
    return {
        "tag": tag,
        "model": model_path.name,
        "providers": session.get_providers(),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "repeats": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "peak_rss_delta_mb": (
            None
            if rss_before is None or rss_after is None
            else round(max(0.0, rss_after - rss_before), 2)
        ),
    }


def run_bench_quant(args: argparse.Namespace) -> int:
    """Benchmark FP32 (and optional INT8) ONNX models on this CPU."""
    out_json = Path(args.out_json)
    _assert_safe_path(args.fp32)
    _assert_safe_path(out_json)
    if args.int8:
        _assert_safe_path(args.int8)
    if args.image:
        image_path = Path(args.image)
        _assert_safe_path(image_path)
        rgb = load_image_srgb(image_path).rgb
    else:
        yy, xx = np.mgrid[:UNET_INPUT_SIZE, :UNET_INPUT_SIZE]
        base = np.stack([xx, yy, (xx + yy) // 2], axis=-1).astype(np.uint8)
        rgb = np.ascontiguousarray(base)
    feed = preprocess_unet_rgb(rgb, size=UNET_INPUT_SIZE)

    rows = [_bench_model("fp32", Path(args.fp32), feed, args.warmup, args.repeats)]
    if args.int8:
        rows.append(_bench_model("int8", Path(args.int8), feed, args.warmup, args.repeats))

    if len(rows) == 2:
        fp32_row, int8_row = rows
        int8_row["speedup_p50"] = round(
            float(fp32_row["p50_ms"]) / max(1e-9, float(int8_row["p50_ms"])), 4
        )
        int8_row["size_ratio"] = round(
            float(int8_row["size_mb"]) / max(1e-9, float(fp32_row["size_mb"])), 4
        )

    report: dict[str, Any] = {
        "experiment": "bench_quant",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python_version": sys.version.split()[0],
        },
        "input_shape": list(feed.shape),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "models": rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# LeafTrace Phase 4 FP32 vs INT8 CPU benchmark",
        "",
        f"- generated: {report['ts_utc']}",
        f"- input: {report['input_shape']}, warmup: {args.warmup}, repeats: {args.repeats}",
        "",
        "| model | size MB | P50 ms | P95 ms | mean ms |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['tag']} ({row['model']}) | {row['size_mb']} | {row['p50_ms']} | "
            f"{row['p95_ms']} | {row['mean_ms']} |"
        )
    md_path = out_json.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"out_json": str(out_json), "out_md": str(md_path), "models": rows},
                     ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argparse CLI with the ``gate-c`` and ``bench-quant`` modes."""
    parser = argparse.ArgumentParser(description="LeafTrace Phase 4 gate evaluator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gate = sub.add_parser("gate-c", help="Gate C: U-Net vs python_rule and baselines")
    p_gate.add_argument("--model", required=True, help="Path to leaftrace_unet.onnx")
    p_gate.add_argument("--val-dir", default=str(DEFAULT_DS17_VAL_DIR))
    p_gate.add_argument("--split-csv", default=str(DEFAULT_SPLIT_DEV_CSV))
    p_gate.add_argument(
        "--train-label-dir",
        default=str(DEFAULT_TRAIN_LABEL_DIR),
        help="DS-16 train manual labels; their mean lesion %% is the fixed_mean baseline",
    )
    p_gate.add_argument(
        "--baseline-mean-ratio",
        type=float,
        default=None,
        help="Override the fixed_mean baseline constant (lesion %%)",
    )
    p_gate.add_argument("--pv-dir", default=str(DEFAULT_PV_COLOR_DIR))
    p_gate.add_argument("--profile", default=None)
    p_gate.add_argument("--healthy-limit", type=int, default=DEFAULT_HEALTHY_LIMIT)
    p_gate.add_argument("--n-resamples", type=int, default=2000)
    p_gate.add_argument("--threads", type=int, default=None)
    p_gate.add_argument("--out-json", default=str(DEFAULT_GATE_C_OUT))
    p_gate.add_argument(
        "--baseline-model",
        default=None,
        help="Optional reference ONNX (e.g. B1); adds a paired Dice-difference CI",
    )
    p_gate.set_defaults(func=run_gate_c)

    p_bench = sub.add_parser("bench-quant", help="Benchmark FP32 vs INT8 ONNX on CPU")
    p_bench.add_argument("--fp32", required=True, help="Path to FP32 ONNX model")
    p_bench.add_argument("--int8", default=None, help="Optional INT8 ONNX model")
    p_bench.add_argument("--image", default=None, help="Optional real image for the input")
    p_bench.add_argument("--warmup", type=int, default=10)
    p_bench.add_argument("--repeats", type=int, default=50)
    p_bench.add_argument("--out-json", default=str(DEFAULT_BENCH_OUT))
    p_bench.set_defaults(func=run_bench_quant)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch the selected mode."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

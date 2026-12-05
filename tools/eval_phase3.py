"""Phase 3 validation and CPU latency benchmark CLI for LeafTrace.

Reads only validation/development manifests and user-supplied validation mask
folders; never accesses sealed test artifacts.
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
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from leaftrace.constants import KPI, MIN_LEAF_AREA_RATIO, SEED, WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import LEAF_METHODS, segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from leaftrace.core.quantify import quantify_masks
from leaftrace.core.types import LesionResult, RuleProfile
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
from leaftrace.paths import data_root, is_sealed_path, work_root

DEFAULT_SPLIT_DEV_CSV = work_root() / "phase1" / "split_v1_dev.csv"
DEFAULT_PV_COLOR_DIR = data_root() / "raw" / "ds01_plantvillage" / "color"
DEFAULT_DS19_INV_CSV = work_root() / "phase1" / "inventory" / "ds19_paper_bg_inventory.csv"
DEFAULT_DS19_DIR = data_root() / "raw" / "ds19_paper_bg"
DEFAULT_E19_OUT = work_root() / "phase3" / "e19_benchmark.json"
DEFAULT_VAL_SUITE_OUT = work_root() / "phase3" / "val_suite_report.json"

_FORBIDDEN_PATH_TOKENS = ("leaftrace_sealed", "test_manifest_pending_seal")


def _assert_safe_path(path: Path) -> None:
    """Reject any path pointing to sealed test data or pending test manifests."""
    norm = str(path).replace("\\", "/").lower()
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in norm:
            raise PermissionError(f"Access to sealed path is forbidden: {path}")
    if is_sealed_path(path):
        raise PermissionError(f"Access to sealed path is forbidden: {path}")


def _lesion_dice_ci(
    dices: list[float | None], group_ids: list[str], n_resamples: int
) -> tuple[float, float, float]:
    """Bootstrap CI of lesion Dice over images that actually have GT lesion pixels."""
    vals, groups = defined_lesion_dice(dices, group_ids)
    return cluster_bootstrap_ci(vals, groups, n_resamples=n_resamples, seed=SEED)


def _round_ci(triple: tuple[float, float, float], digits: int = 4) -> dict[str, float]:
    return {
        "point": round(triple[0], digits),
        "ci_lo": round(triple[1], digits),
        "ci_hi": round(triple[2], digits),
    }


def _summarize_ms(samples: list[float]) -> dict[str, float | int]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _load_val_rows(split_csv: Path) -> list[dict[str, str]]:
    _assert_safe_path(split_csv)
    with split_csv.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if any(r.get("split") == "test" for r in rows):
        raise AssertionError(f"{split_csv} must never contain test split rows")
    return [r for r in rows if r.get("split") == "val"]


def _load_ds19_paths(inv_csv: Path, ds19_dir: Path) -> list[Path]:
    _assert_safe_path(inv_csv)
    _assert_safe_path(ds19_dir)
    with inv_csv.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    ok_rows = [
        r for r in rows if r.get("status") == "ok" and not (r.get("dup_of") or "").strip()
    ]
    ok_rows.sort(key=lambda r: r["relpath"])
    return [ds19_dir / r["relpath"] for r in ok_rows]


def _benchmark_tier(
    image_paths: list[Path],
    profile: RuleProfile,
    *,
    warmup: int,
    repeats: int,
    kpi_p95_max_ms: float,
) -> dict[str, object]:
    """Measure decode+resize once per image and core analyze_ms over images x repeats."""
    work_arrays: list[np.ndarray] = []
    decode_resize_samples: list[float] = []
    decode_only_samples: list[float] = []
    resize_only_samples: list[float] = []
    work_shapes: set[tuple[int, int]] = set()
    src_shapes: set[tuple[int, int]] = set()

    for img_path in image_paths:
        t_dec0 = time.perf_counter()
        loaded = load_image_srgb(img_path)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        src_h, src_w = loaded.rgb.shape[:2]
        src_shapes.add((src_w, src_h))
        tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
        t_res0 = time.perf_counter()
        work_rgb = resize_area_int(loaded.rgb, tw, th) if (tw, th) != (src_w, src_h) else loaded.rgb
        resize_ms = (time.perf_counter() - t_res0) * 1000.0

        work_shapes.add((tw, th))
        work_arrays.append(work_rgb)
        decode_only_samples.append(decode_ms)
        resize_only_samples.append(resize_ms)
        decode_resize_samples.append(decode_ms + resize_ms)

    for i in range(warmup):
        analyze_rgb_array(work_arrays[i % len(work_arrays)], profile)

    analyze_samples: list[float] = []
    for _ in range(repeats):
        for work_rgb in work_arrays:
            res = analyze_rgb_array(work_rgb, profile)
            analyze_samples.append(res.analyze_ms)

    analyze_stats = _summarize_ms(analyze_samples)
    decode_resize_stats = _summarize_ms(decode_resize_samples)
    passed = float(analyze_stats["p95"]) <= kpi_p95_max_ms

    return {
        "n_images": len(image_paths),
        "repeats": repeats,
        "total_runs": len(analyze_samples),
        "warmup": warmup,
        "src_sizes_sample": [list(s) for s in sorted(src_shapes)[:5]],
        "work_sizes_sample": [list(s) for s in sorted(work_shapes)[:5]],
        "decode_ms": _summarize_ms(decode_only_samples),
        "resize_ms": _summarize_ms(resize_only_samples),
        "decode_resize_ms": decode_resize_stats,
        "analyze_ms": analyze_stats,
        "kpi_p95_max_ms": kpi_p95_max_ms,
        "pass": passed,
    }


def run_e19(args: argparse.Namespace) -> int:
    """Execute the E-19 CPU latency benchmark (256px val and <=1024px DS-19)."""
    profile = load_profile(args.profile)
    out_path = Path(args.out)
    _assert_safe_path(out_path)

    val_rows = sorted(_load_val_rows(Path(args.split_csv)), key=lambda r: r["relpath"])
    rng_256 = random.Random(SEED)
    rng_256.shuffle(val_rows)
    pv_dir = Path(args.pv_dir)
    _assert_safe_path(pv_dir)
    val_paths = [pv_dir / r["relpath"] for r in val_rows[: args.n_images]]
    if len(val_paths) < args.n_images:
        raise RuntimeError(f"Expected {args.n_images} val images, found {len(val_paths)}")

    ds19_pool = _load_ds19_paths(Path(args.ds19_inv), Path(args.ds19_dir))
    rng_1024 = random.Random(SEED)
    rng_1024.shuffle(ds19_pool)
    ds19_paths = ds19_pool[: args.n_images]
    if len(ds19_paths) < args.n_images:
        raise RuntimeError(f"Expected {args.n_images} DS-19 images, found {len(ds19_paths)}")

    tier_256 = _benchmark_tier(
        val_paths,
        profile,
        warmup=args.warmup,
        repeats=args.repeats,
        kpi_p95_max_ms=KPI["cpu256_p95_ms"],
    )
    tier_1024 = _benchmark_tier(
        ds19_paths,
        profile,
        warmup=args.warmup,
        repeats=args.repeats,
        kpi_p95_max_ms=KPI["cpu1024_p95_ms"],
    )

    report = {
        "experiment": "E-19",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": sys.version.split()[0],
        },
        "profile": {
            "version": profile.version,
            "params_hash": profile.params_hash,
            "q_index": profile.q_index,
            "morph_kernel": profile.morph_kernel,
        },
        "cpu_256": tier_256,
        "cpu_1024": tier_1024,
        "overall_pass": bool(tier_256["pass"] and tier_1024["pass"]),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "out": str(out_path),
        "cpu_256_analyze_ms": tier_256["analyze_ms"],
        "cpu_256_decode_resize_ms": tier_256["decode_resize_ms"],
        "cpu_256_pass": tier_256["pass"],
        "cpu_1024_analyze_ms": tier_1024["analyze_ms"],
        "cpu_1024_decode_resize_ms": tier_1024["decode_resize_ms"],
        "cpu_1024_pass": tier_1024["pass"],
        "overall_pass": report["overall_pass"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _detect_lesions_ablation(
    lab: np.ndarray,
    leaf_mask: np.ndarray,
    profile: RuleProfile,
    *,
    morph_kernel: int,
    min_lesion_px_256: int,
) -> LesionResult:
    """Parameterized lesion detection for E-13 ablation delegating directly to core."""
    prof = replace(profile, morph_kernel=morph_kernel)
    return detect_lesions(lab, leaf_mask, prof, min_lesion_px_256=min_lesion_px_256)


def _leaf_status(leaf_mask: np.ndarray) -> str:
    h, w = leaf_mask.shape
    leaf_px = int(np.sum(leaf_mask))
    if leaf_px == 0 or float(leaf_px) < MIN_LEAF_AREA_RATIO * float(h * w):
        return "no_leaf"
    return "ok"


def _load_val_mask_cases(val_dir: Path) -> tuple[list[dict[str, object]], int, list[str]]:
    """Load available labeled validation cases from mapping.csv, images/, and masks/."""
    _assert_safe_path(val_dir)
    mapping_path = val_dir / "mapping.csv"
    with mapping_path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if any(r.get("split") == "test" for r in rows):
        raise AssertionError(f"{mapping_path} must never contain test split rows")

    cases: list[dict[str, object]] = []
    missing: list[str] = []
    for row in rows:
        mask_name = row["expected_mask"]
        mask_path = val_dir / "masks" / mask_name
        if not mask_path.is_file():
            missing.append(mask_name)
            continue
        img_path = val_dir / "images" / row["work_image"]
        loaded = load_image_srgb(img_path)
        rgb = loaded.rgb
        lab = rgb_to_lab(rgb)
        gt_012 = load_manual_mask_012(mask_path)
        if gt_012.shape != rgb.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for {mask_name}: "
                f"rgb {rgb.shape[:2]} vs mask {gt_012.shape}"
            )
        cases.append(
            {
                "index": row.get("index", ""),
                "work_image": row["work_image"],
                "expected_mask": mask_name,
                "class": row.get("class", ""),
                "leaf_id": row.get("leaf_id") or row["work_image"],
                "rgb": rgb,
                "lab": lab,
                "gt_012": gt_012,
            }
        )
    return cases, len(rows), missing


def _load_healthy_val_cases(
    split_csv: Path,
    pv_dir: Path,
    limit: int,
) -> list[dict[str, object]]:
    """Pre-compute Lab and border_mad16 leaf mask for deterministic val healthy leaves."""
    if limit <= 0 or not split_csv.is_file() or not pv_dir.is_dir():
        return []
    val_rows = _load_val_rows(split_csv)
    healthy = sorted(
        [r for r in val_rows if r.get("class") == "Tomato___healthy"],
        key=lambda r: r["relpath"],
    )
    rng = random.Random(SEED)
    rng.shuffle(healthy)
    selected = healthy[:limit]

    out: list[dict[str, object]] = []
    for row in selected:
        rgb = load_image_srgb(pv_dir / row["relpath"]).rgb
        lab = rgb_to_lab(rgb)
        leaf_seg = segment_leaf(rgb, lab, method="border_mad16")
        out.append(
            {
                "relpath": row["relpath"],
                "leaf_id": row.get("leaf_id") or row["relpath"],
                "rgb": rgb,
                "lab": lab,
                "leaf_mask": leaf_seg.mask,
            }
        )
    return out


def _eval_healthy_fp(
    healthy_cases: list[dict[str, object]],
    profile: RuleProfile,
    *,
    morph_kernel: int | None = None,
    min_lesion_px_256: int | None = None,
) -> dict[str, object]:
    n = len(healthy_cases)
    if n == 0:
        return {"n": 0, "fp_count": 0, "failed_count": 0}

    fp_count = 0
    failed_count = 0
    for item in healthy_cases:
        lab = item["lab"]
        leaf_mask = item["leaf_mask"]
        assert isinstance(lab, np.ndarray) and isinstance(leaf_mask, np.ndarray)
        if morph_kernel is None and min_lesion_px_256 is None:
            lesion = detect_lesions(lab, leaf_mask, profile)
        else:
            lesion = _detect_lesions_ablation(
                lab,
                leaf_mask,
                profile,
                morph_kernel=profile.morph_kernel if morph_kernel is None else morph_kernel,
                min_lesion_px_256=9 if min_lesion_px_256 is None else min_lesion_px_256,
            )
        quant = quantify_masks(leaf_mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
        if quant.status != "ok" or quant.ratio_pct is None:
            failed_count += 1
        elif quant.ratio_pct > 1.0:
            fp_count += 1

    rate, lo, hi = wilson_ci(fp_count, n)
    verdict = four_tier_verdict(lo, hi, KPI["healthy_fp_max"], higher_is_better=False, point=rate)
    return {
        "n": n,
        "fp_count": fp_count,
        "failed_count": failed_count,
        "fp_rate": _round_ci((rate, lo, hi), digits=4),
        "verdict": verdict,
    }


def run_val_suite(args: argparse.Namespace) -> int:
    """Run E-05, E-09, E-13, and Baselines 1~3 on available validation masks."""
    val_dir = Path(args.val_dir)
    out_path = Path(args.out)
    _assert_safe_path(val_dir)
    _assert_safe_path(out_path)

    profile = load_profile(args.profile)
    cases, expected_masks, missing_masks = _load_val_mask_cases(val_dir)
    healthy_cases = _load_healthy_val_cases(
        Path(args.split_csv), Path(args.pv_dir), args.healthy_val_limit
    )
    n_resamples = int(args.n_resamples)
    group_ids = [str(c["leaf_id"]) for c in cases]

    e05_methods: dict[str, object] = {}
    e05_leaf_dices: dict[str, list[float]] = {}
    e05_masks_border: list[np.ndarray] = []

    if cases:
        for method in LEAF_METHODS:
            leaf_dices: list[float] = []
            edge_recalls: list[float] = []
            fallbacks = 0
            failed_count = 0
            for c in cases:
                rgb = c["rgb"]
                lab = c["lab"]
                gt_012 = c["gt_012"]
                assert isinstance(rgb, np.ndarray)
                assert isinstance(lab, np.ndarray)
                assert isinstance(gt_012, np.ndarray)
                seg = segment_leaf(rgb, lab, method=method)
                if method == "border_mad16":
                    e05_masks_border.append(seg.mask)
                if seg.fallback_used:
                    fallbacks += 1
                status = _leaf_status(seg.mask)
                ev = evaluate_mask_pair(seg.mask, np.zeros_like(seg.mask), gt_012, status=status)
                leaf_dices.append(ev.leaf_dice)
                if ev.edge_lesion_recall is not None:
                    edge_recalls.append(ev.edge_lesion_recall)
                if ev.failed:
                    failed_count += 1

            e05_leaf_dices[method] = leaf_dices
            ci = cluster_bootstrap_ci(leaf_dices, group_ids, n_resamples=n_resamples, seed=SEED)
            verdict = four_tier_verdict(
                ci[1], ci[2], KPI["leaf_dice_min"], higher_is_better=True, point=ci[0]
            )
            e05_methods[method] = {
                "leaf_dice": _round_ci(ci, digits=4),
                "leaf_dice_verdict": verdict,
                "edge_lesion_recall_mean": (
                    round(float(np.mean(edge_recalls)), 4) if edge_recalls else None
                ),
                "edge_lesion_case_count": len(edge_recalls),
                "fallback_count": fallbacks,
                "failed_count": failed_count,
            }

        e05_paired: dict[str, object] = {}
        for other in ("exg_exr", "lab_chroma_otsu"):
            diff_ci = paired_cluster_bootstrap_diff(
                e05_leaf_dices["border_mad16"],
                e05_leaf_dices[other],
                group_ids,
                n_resamples=n_resamples,
                seed=SEED,
            )
            e05_paired[f"border_mad16_minus_{other}"] = _round_ci(diff_ci, digits=4)
    else:
        e05_paired = {}

    e09_sweep: list[dict[str, object]] = []
    for q_idx in range(len(profile.d2_ladder)):
        q_prof = replace(profile, q_index=q_idx)
        entry: dict[str, object] = {
            "q_index": q_idx,
            "d2_threshold": profile.d2_ladder[q_idx],
            "healthy_val": _eval_healthy_fp(healthy_cases, q_prof),
        }
        if cases:
            e2e_dice: list[float | None] = []
            e2e_err: list[float] = []
            gt_ratios: list[float] = []
            pred_ratios: list[float] = []
            inj_dice: list[float | None] = []
            inj_err: list[float] = []
            inj_pred_ratios: list[float] = []

            for c, leaf_mask in zip(cases, e05_masks_border, strict=True):
                lab = c["lab"]
                gt_012 = c["gt_012"]
                assert isinstance(lab, np.ndarray) and isinstance(gt_012, np.ndarray)

                lesion = detect_lesions(lab, leaf_mask, q_prof)
                quant = quantify_masks(leaf_mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
                ev = evaluate_mask_pair(leaf_mask, lesion.mask_mid, gt_012, status=quant.status)
                e2e_dice.append(ev.lesion_dice)
                e2e_err.append(ev.ratio_abs_err_pp)
                gt_ratios.append(ev.gt_ratio_pct)
                pred_ratios.append(0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct)

                gt_leaf = gt_012 >= 1
                lesion_inj = detect_lesions(lab, gt_leaf, q_prof)
                ev_inj = evaluate_mask_pair(
                    gt_leaf, lesion_inj.mask_mid, gt_012, status="ok", gt_leaf_injected=True
                )
                inj_dice.append(ev_inj.lesion_dice)
                inj_err.append(ev_inj.ratio_abs_err_pp)
                inj_pred_ratios.append(
                    0.0 if ev_inj.pred_ratio_pct is None else ev_inj.pred_ratio_pct
                )

            dice_ci = _lesion_dice_ci(e2e_dice, group_ids, n_resamples)
            mae_ci = cluster_bootstrap_ci(e2e_err, group_ids, n_resamples=n_resamples, seed=SEED)
            ccc_val = lins_ccc(gt_ratios, pred_ratios)
            inj_dice_ci = _lesion_dice_ci(inj_dice, group_ids, n_resamples)
            inj_mae_ci = cluster_bootstrap_ci(
                inj_err, group_ids, n_resamples=n_resamples, seed=SEED
            )
            entry["end_to_end"] = {
                "lesion_dice": _round_ci(dice_ci, digits=4),
                "lesion_dice_verdict": four_tier_verdict(
                    dice_ci[1],
                    dice_ci[2],
                    KPI["lesion_dice_min"],
                    higher_is_better=True,
                    point=dice_ci[0],
                ),
                "ratio_mae_pp": _round_ci(mae_ci, digits=4),
                "ratio_mae_verdict": four_tier_verdict(
                    mae_ci[1],
                    mae_ci[2],
                    KPI["ratio_mae_max_pp"],
                    higher_is_better=False,
                    point=mae_ci[0],
                ),
                "lins_ccc": round(ccc_val, 4),
            }
            entry["gt_leaf_injected"] = {
                "lesion_dice": _round_ci(inj_dice_ci, digits=4),
                "ratio_mae_pp": _round_ci(inj_mae_ci, digits=4),
                "lins_ccc": round(lins_ccc(gt_ratios, inj_pred_ratios), 4),
            }
        e09_sweep.append(entry)

    e13_ablation: list[dict[str, object]] = []
    for morph_k in (0, 3):
        for min_px in (1, 5, 9, 16):
            row_entry: dict[str, object] = {
                "morph_kernel": morph_k,
                "min_lesion_px": min_px,
                "healthy_val": _eval_healthy_fp(
                    healthy_cases,
                    profile,
                    morph_kernel=morph_k,
                    min_lesion_px_256=min_px,
                ),
            }
            if cases:
                dices: list[float | None] = []
                errs: list[float] = []
                gt_r: list[float] = []
                pr_r: list[float] = []
                for c, leaf_mask in zip(cases, e05_masks_border, strict=True):
                    lab = c["lab"]
                    gt_012 = c["gt_012"]
                    assert isinstance(lab, np.ndarray) and isinstance(gt_012, np.ndarray)
                    lesion = _detect_lesions_ablation(
                        lab,
                        leaf_mask,
                        profile,
                        morph_kernel=morph_k,
                        min_lesion_px_256=min_px,
                    )
                    quant = quantify_masks(
                        leaf_mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi
                    )
                    ev = evaluate_mask_pair(
                        leaf_mask, lesion.mask_mid, gt_012, status=quant.status
                    )
                    dices.append(ev.lesion_dice)
                    errs.append(ev.ratio_abs_err_pp)
                    gt_r.append(ev.gt_ratio_pct)
                    pr_r.append(0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct)

                row_entry["lesion_dice"] = _round_ci(
                    _lesion_dice_ci(dices, group_ids, n_resamples),
                    digits=4,
                )
                row_entry["ratio_mae_pp"] = _round_ci(
                    cluster_bootstrap_ci(errs, group_ids, n_resamples=n_resamples, seed=SEED),
                    digits=4,
                )
                row_entry["lins_ccc"] = round(lins_ccc(gt_r, pr_r), 4)
            e13_ablation.append(row_entry)

    baselines_report: dict[str, object] = {}
    if cases:
        prop_dice: list[float | None] = []
        prop_err: list[float] = []
        gt_ratios_all: list[float] = []
        prop_ratios: list[float] = []

        for c, leaf_mask in zip(cases, e05_masks_border, strict=True):
            lab = c["lab"]
            gt_012 = c["gt_012"]
            assert isinstance(lab, np.ndarray) and isinstance(gt_012, np.ndarray)
            lesion = detect_lesions(lab, leaf_mask, profile)
            quant = quantify_masks(leaf_mask, lesion.mask_lo, lesion.mask_mid, lesion.mask_hi)
            ev = evaluate_mask_pair(leaf_mask, lesion.mask_mid, gt_012, status=quant.status)
            prop_dice.append(ev.lesion_dice)
            prop_err.append(ev.ratio_abs_err_pp)
            gt_ratios_all.append(ev.gt_ratio_pct)
            prop_ratios.append(0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct)

        mean_ratio_ref = (
            float(args.baseline_mean_ratio)
            if args.baseline_mean_ratio is not None
            else float(np.mean(gt_ratios_all))
        )

        baseline_specs = ("always_zero", "fixed_mean", "a_star_otsu")
        baseline_results: dict[str, object] = {
            "proposed_rule": {
                "lesion_dice": _round_ci(
                    _lesion_dice_ci(prop_dice, group_ids, n_resamples),
                    digits=4,
                ),
                "ratio_mae_pp": _round_ci(
                    cluster_bootstrap_ci(prop_err, group_ids, n_resamples=n_resamples, seed=SEED),
                    digits=4,
                ),
                "lins_ccc": round(lins_ccc(gt_ratios_all, prop_ratios), 4),
            },
            "fixed_mean_ratio_used": round(mean_ratio_ref, 4),
        }

        for bname in baseline_specs:
            b_dice: list[float | None] = []
            b_err: list[float] = []
            b_ratios: list[float] = []
            for c, leaf_mask in zip(cases, e05_masks_border, strict=True):
                lab = c["lab"]
                gt_012 = c["gt_012"]
                assert isinstance(lab, np.ndarray) and isinstance(gt_012, np.ndarray)
                if bname == "always_zero":
                    pred = always_zero_ratio(leaf_mask)
                    ev = evaluate_mask_pair(leaf_mask, pred.lesion_mask, gt_012, status="ok")
                    b_dice.append(ev.lesion_dice)
                    b_err.append(abs(pred.ratio_pct - ev.gt_ratio_pct))
                    b_ratios.append(pred.ratio_pct)
                elif bname == "fixed_mean":
                    pred = fixed_mean_ratio(leaf_mask, mean_ratio_ref)
                    ev = evaluate_mask_pair(leaf_mask, pred.lesion_mask, gt_012, status="ok")
                    b_dice.append(ev.lesion_dice)
                    b_err.append(abs(pred.ratio_pct - ev.gt_ratio_pct))
                    b_ratios.append(pred.ratio_pct)
                else:
                    pred = a_star_otsu_lesion(lab, leaf_mask)
                    status = _leaf_status(leaf_mask)
                    ev = evaluate_mask_pair(leaf_mask, pred.lesion_mask, gt_012, status=status)
                    b_dice.append(ev.lesion_dice)
                    b_err.append(ev.ratio_abs_err_pp)
                    b_ratios.append(0.0 if ev.pred_ratio_pct is None else ev.pred_ratio_pct)

            pa, pb, pg = paired_defined_lesion_dice(prop_dice, b_dice, group_ids)
            dice_diff = paired_cluster_bootstrap_diff(
                pa, pb, pg, n_resamples=n_resamples, seed=SEED
            )
            mae_diff = paired_cluster_bootstrap_diff(
                prop_err, b_err, group_ids, n_resamples=n_resamples, seed=SEED
            )
            baseline_results[bname] = {
                "lesion_dice": _round_ci(
                    _lesion_dice_ci(b_dice, group_ids, n_resamples),
                    digits=4,
                ),
                "ratio_mae_pp": _round_ci(
                    cluster_bootstrap_ci(b_err, group_ids, n_resamples=n_resamples, seed=SEED),
                    digits=4,
                ),
                "lins_ccc": round(lins_ccc(gt_ratios_all, b_ratios), 4),
                "paired_proposed_minus_baseline_dice": _round_ci(dice_diff, digits=4),
                "paired_proposed_minus_baseline_mae_pp": _round_ci(mae_diff, digits=4),
            }
        baselines_report = baseline_results

    report = {
        "experiment": "val-suite",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "val_dir": str(val_dir),
        "available_masks": len(cases),
        "expected_masks": expected_masks,
        "missing_masks": missing_masks,
        "healthy_val_count": len(healthy_cases),
        "profile": {
            "version": profile.version,
            "params_hash": profile.params_hash,
            "q_index": profile.q_index,
            "morph_kernel": profile.morph_kernel,
        },
        "e05_leaf_seg": {
            "methods": e05_methods,
            "paired_diffs": e05_paired,
        },
        "e09_q_sweep": e09_sweep,
        "e13_postproc_ablation": e13_ablation,
        "baselines": baselines_report,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "out": str(out_path),
        "masks": f"{len(cases)}/{expected_masks}",
        "healthy_val_count": len(healthy_cases),
        "e05_leaf_dice": {
            m: e05_methods[m]["leaf_dice"]["point"] for m in e05_methods
        },
        "e09_summary": [
            {
                "q_index": row["q_index"],
                "lesion_dice": (
                    row["end_to_end"]["lesion_dice"]["point"] if "end_to_end" in row else None
                ),
                "ratio_mae_pp": (
                    row["end_to_end"]["ratio_mae_pp"]["point"] if "end_to_end" in row else None
                ),
                "healthy_fp_rate": (
                    row["healthy_val"]["fp_rate"]["point"]
                    if "fp_rate" in row["healthy_val"]
                    else None
                ),
            }
            for row in e09_sweep
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 3 benchmarks and validation experiments."""
    parser = argparse.ArgumentParser(description="LeafTrace Phase 3 evaluation runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_e19 = sub.add_parser("e19", help="Run E-19 CPU latency benchmark (256px and <=1024px)")
    p_e19.add_argument("--out", default=str(DEFAULT_E19_OUT), help="Output JSON path")
    p_e19.add_argument("--split-csv", default=str(DEFAULT_SPLIT_DEV_CSV))
    p_e19.add_argument("--pv-dir", default=str(DEFAULT_PV_COLOR_DIR))
    p_e19.add_argument("--ds19-inv", default=str(DEFAULT_DS19_INV_CSV))
    p_e19.add_argument("--ds19-dir", default=str(DEFAULT_DS19_DIR))
    p_e19.add_argument("--profile", default=None)
    p_e19.add_argument("--warmup", type=int, default=10)
    p_e19.add_argument("--n-images", type=int, default=50)
    p_e19.add_argument("--repeats", type=int, default=20)
    p_e19.set_defaults(func=run_e19)

    p_val = sub.add_parser(
        "val-suite", help="Run E-05, E-09, E-13, and Baselines 1~3 on validation masks"
    )
    p_val.add_argument("--val-dir", required=True, help="Validation folder with images/ and masks/")
    p_val.add_argument("--split-csv", default=str(DEFAULT_SPLIT_DEV_CSV))
    p_val.add_argument("--pv-dir", default=str(DEFAULT_PV_COLOR_DIR))
    p_val.add_argument("--profile", default=None)
    p_val.add_argument("--healthy-val-limit", type=int, default=100)
    p_val.add_argument("--baseline-mean-ratio", type=float, default=None)
    p_val.add_argument("--n-resamples", type=int, default=2000)
    p_val.add_argument("--out", default=str(DEFAULT_VAL_SUITE_OUT))
    p_val.set_defaults(func=run_val_suite)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the requested Phase 3 subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

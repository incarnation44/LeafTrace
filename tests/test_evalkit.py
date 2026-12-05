"""Unit tests for leaftrace.evalkit and core dependency isolation."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from leaftrace.constants import SEED
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.evalkit import (
    PERTURBATION_NAMES,
    a_star_otsu_lesion,
    always_zero_ratio,
    apply_perturbation,
    binary_dice,
    cluster_bootstrap_ci,
    defined_lesion_dice,
    edge_lesion_recall,
    evaluate_mask_pair,
    fixed_mean_ratio,
    four_tier_verdict,
    linear_to_srgb,
    lins_ccc,
    load_manual_mask_012,
    paired_cluster_bootstrap_diff,
    paired_defined_lesion_dice,
    srgb_to_linear,
    wilson_ci,
)


def _save_gray_png(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)
    return path


def test_load_manual_mask_012_valid_and_rejects_invalid(tmp_path: Path) -> None:
    """Accept valid {0,128,255} masks and reject invalid gray values, non-L mode, or detached lesions."""
    valid = np.zeros((32, 32), dtype=np.uint8)
    valid[6:26, 6:26] = 128
    valid[12:18, 12:18] = 255
    valid_path = _save_gray_png(tmp_path / "valid.png", valid)

    loaded = load_manual_mask_012(valid_path)
    assert loaded.dtype == np.uint8
    assert loaded.shape == (32, 32)
    assert set(np.unique(loaded).tolist()) == {0, 1, 2}
    assert int(np.sum(loaded == 2)) == 36
    assert int(np.sum(loaded == 1)) == 400 - 36

    # Healthy-only mask (no lesion pixels) is valid.
    healthy_only = np.zeros((16, 16), dtype=np.uint8)
    healthy_only[4:12, 4:12] = 128
    h_loaded = load_manual_mask_012(_save_gray_png(tmp_path / "healthy.png", healthy_only))
    assert set(np.unique(h_loaded).tolist()) == {0, 1}

    # Diagonal 8-adjacency between lesion and healthy leaf is valid.
    diag = np.zeros((16, 16), dtype=np.uint8)
    diag[4:8, 4:8] = 128
    diag[8, 8] = 255
    d_loaded = load_manual_mask_012(_save_gray_png(tmp_path / "diag.png", diag))
    assert d_loaded[8, 8] == 2

    # Invalid gray level (e.g., antialiased 127).
    bad_gray = valid.copy()
    bad_gray[5, 5] = 127
    with pytest.raises(ValueError, match="invalid pixel values"):
        load_manual_mask_012(_save_gray_png(tmp_path / "bad_gray.png", bad_gray))

    # Detached lesion component in background (not 8-adjacent to 128).
    detached = valid.copy()
    detached[1:3, 1:3] = 255
    with pytest.raises(ValueError, match="Detached lesion"):
        load_manual_mask_012(_save_gray_png(tmp_path / "detached.png", detached))

    # Lesion-only mask with zero healthy pixels is detached.
    lesion_only = np.zeros((16, 16), dtype=np.uint8)
    lesion_only[4:8, 4:8] = 255
    with pytest.raises(ValueError, match="no healthy leaf"):
        load_manual_mask_012(_save_gray_png(tmp_path / "lesion_only.png", lesion_only))

    # RGB mode rejected.
    rgb_path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(rgb_path)
    with pytest.raises(ValueError, match="grayscale"):
        load_manual_mask_012(rgb_path)


def test_binary_dice_edge_recall_ccc_and_failure_in_denominator() -> None:
    """Verify Dice edge cases, edge lesion recall, Lin's CCC, gt_leaf_injected, and failure penalties."""
    empty = np.zeros((10, 10), dtype=bool)
    one = np.zeros((10, 10), dtype=bool)
    one[2:6, 2:6] = True
    half = np.zeros((10, 10), dtype=bool)
    half[2:6, 2:4] = True

    assert binary_dice(empty, empty) == 1.0
    assert binary_dice(empty, one) == 0.0
    assert binary_dice(one, empty) == 0.0
    assert binary_dice(one, one) == 1.0
    assert math.isclose(binary_dice(half, one), (2.0 * 8.0) / 24.0, rel_tol=1e-12)

    gt = np.zeros((40, 40), dtype=np.uint8)
    gt[10:30, 10:30] = 1
    gt[10:14, 15:25] = 2  # lesion touching upper leaf edge

    pred_leaf = np.zeros((40, 40), dtype=bool)
    pred_leaf[12:30, 10:30] = True  # misses top 2 rows of edge lesion
    pred_lesion = np.zeros((40, 40), dtype=bool)
    pred_lesion[12:14, 15:25] = True

    rec = edge_lesion_recall(pred_leaf, gt >= 1, gt == 2, border_px=4)
    assert rec is not None
    assert math.isclose(rec, 0.5, abs_tol=1e-9)

    res_ok = evaluate_mask_pair(pred_leaf, pred_lesion, gt, status="ok")
    assert not res_ok.failed
    assert not res_ok.gt_leaf_injected
    assert math.isclose(res_ok.gt_ratio_pct, 10.0, abs_tol=1e-9)
    assert res_ok.pred_ratio_pct is not None
    assert res_ok.edge_lesion_recall is not None

    # Failure-in-denominator: non-ok status or empty pred_leaf when gt has leaf.
    res_err = evaluate_mask_pair(pred_leaf, pred_lesion, gt, status="no_leaf")
    assert res_err.failed is True
    assert res_err.leaf_dice == 0.0
    assert res_err.lesion_dice == 0.0
    assert res_err.ratio_abs_err_pp == 100.0
    assert res_err.pred_ratio_pct is None

    res_empty = evaluate_mask_pair(np.zeros((40, 40), dtype=bool), pred_lesion, gt, status="ok")
    assert res_empty.failed is True
    assert res_empty.leaf_dice == 0.0
    assert res_empty.lesion_dice == 0.0
    assert res_empty.ratio_abs_err_pp == 100.0

    # gt_leaf_injected overrides pred_leaf with gt_leaf.
    res_inj = evaluate_mask_pair(
        None, gt == 2, gt, status="ok", gt_leaf_injected=True
    )
    assert res_inj.gt_leaf_injected is True
    assert res_inj.leaf_dice == 1.0
    assert res_inj.lesion_dice == 1.0
    assert res_inj.ratio_abs_err_pp == 0.0

    # Lin's CCC checks.
    y_true = [0.0, 5.0, 10.0, 20.0, 40.0]
    assert math.isclose(lins_ccc(y_true, y_true), 1.0, abs_tol=1e-12)
    shifted = [v + 10.0 for v in y_true]
    ccc_shifted = lins_ccc(y_true, shifted)
    assert 0.0 < ccc_shifted < 1.0
    assert math.isclose(lins_ccc([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]), 1.0, abs_tol=1e-12)


def test_stats_cluster_bootstrap_wilson_and_four_tier_verdict() -> None:
    """Verify cluster bootstrap determinism/CI, paired diffs, Wilson CI, and all 4 verdicts."""
    vals = [0.80, 0.82, 0.88, 0.90, 0.94, 0.96, 0.85, 0.87]
    groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]
    pt1, lo1, hi1 = cluster_bootstrap_ci(vals, groups, n_resamples=500, seed=SEED)
    pt2, lo2, hi2 = cluster_bootstrap_ci(vals, groups, n_resamples=500, seed=SEED)
    assert (pt1, lo1, hi1) == (pt2, lo2, hi2)
    assert lo1 <= pt1 <= hi1
    assert math.isclose(pt1, float(np.mean(vals)), rel_tol=1e-12)

    worse = [v - 0.15 for v in vals]
    d_pt, d_lo, d_hi = paired_cluster_bootstrap_diff(
        vals, worse, groups, n_resamples=500, seed=SEED
    )
    assert math.isclose(d_pt, 0.15, abs_tol=1e-12)
    assert math.isclose(d_lo, 0.15, abs_tol=1e-12)
    assert math.isclose(d_hi, 0.15, abs_tol=1e-12)

    rate0, w_lo0, w_hi0 = wilson_ci(0, 100)
    assert rate0 == 0.0
    assert w_lo0 == 0.0
    assert 0.03 < w_hi0 < 0.04

    rate5, w_lo5, w_hi5 = wilson_ci(5, 100)
    assert math.isclose(rate5, 0.05, abs_tol=1e-12)
    assert 0.0 < w_lo5 < rate5 < w_hi5 < 0.15

    # Higher is better: all 4 tiers.
    assert four_tier_verdict(0.91, 0.96, 0.90, higher_is_better=True) == "PASS_CERTAIN"
    assert (
        four_tier_verdict(0.88, 0.95, 0.90, higher_is_better=True, point=0.92)
        == "PASS_BORDERLINE"
    )
    assert (
        four_tier_verdict(0.84, 0.92, 0.90, higher_is_better=True, point=0.88)
        == "FAIL_BORDERLINE"
    )
    assert four_tier_verdict(0.80, 0.89, 0.90, higher_is_better=True) == "FAIL_CERTAIN"

    # Lower is better: all 4 tiers.
    assert four_tier_verdict(1.0, 4.5, 5.0, higher_is_better=False) == "PASS_CERTAIN"
    assert (
        four_tier_verdict(3.0, 6.0, 5.0, higher_is_better=False, point=4.5)
        == "PASS_BORDERLINE"
    )
    assert (
        four_tier_verdict(4.0, 7.0, 5.0, higher_is_better=False, point=5.5)
        == "FAIL_BORDERLINE"
    )
    assert four_tier_verdict(5.5, 8.0, 5.0, higher_is_better=False) == "FAIL_CERTAIN"


def test_baselines_1_2_3() -> None:
    """Verify always_zero, fixed_mean, and a_star_otsu baselines on a synthetic leaf."""
    h, w = 64, 64
    rgb = np.full((h, w, 3), (200, 200, 200), dtype=np.uint8)
    leaf = np.zeros((h, w), dtype=bool)
    leaf[12:52, 12:52] = True
    rgb[leaf] = (55, 140, 48)
    lesion_gt = np.zeros((h, w), dtype=bool)
    lesion_gt[22:34, 22:34] = True
    rgb[lesion_gt] = (155, 78, 42)

    b1 = always_zero_ratio(leaf)
    assert b1.ratio_pct == 0.0
    assert not np.any(b1.lesion_mask)
    assert b1.method == "always_zero"

    b2 = fixed_mean_ratio(leaf, 12.5)
    assert b2.ratio_pct == 12.5
    assert not np.any(b2.lesion_mask)
    assert b2.method == "fixed_mean"

    lab = rgb_to_lab(rgb)
    b3 = a_star_otsu_lesion(lab, leaf)
    assert b3.method == "a_star_otsu"
    assert binary_dice(b3.lesion_mask, lesion_gt) > 0.95
    expected_ratio = 100.0 * float(np.sum(lesion_gt)) / float(np.sum(leaf))
    assert math.isclose(b3.ratio_pct, expected_ratio, abs_tol=0.5)


def test_all_15_perturbations_deterministic_and_srgb_roundtrip() -> None:
    """Verify exact sRGB<->linear roundtrip and all 15 perturbations preserve uint8 shape."""
    ramp = np.arange(256, dtype=np.uint8)
    assert np.array_equal(linear_to_srgb(srgb_to_linear(ramp)), ramp)

    assert len(PERTURBATION_NAMES) == 15
    assert len(set(PERTURBATION_NAMES)) == 15

    rng = np.random.default_rng(SEED)
    img = rng.integers(20, 235, size=(64, 80, 3), dtype=np.uint8)

    for name in PERTURBATION_NAMES:
        out1 = apply_perturbation(img, name, seed=SEED)
        out2 = apply_perturbation(img, name, seed=SEED)
        assert out1.dtype == np.uint8
        assert out1.shape == img.shape
        assert np.array_equal(out1, out2)
        assert not np.array_equal(out1, img), f"Perturbation {name} produced no change"

    with pytest.raises(ValueError, match="Unknown perturbation"):
        apply_perturbation(img, "unknown_mode")


def test_core_has_no_evalkit_or_gui_imports() -> None:
    """Static AST check ensuring src/leaftrace/core never imports evalkit, gui, or PySide6."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "leaftrace" / "core"
    forbidden = ("evalkit", "gui", "PySide6")
    for py_file in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name.split("."), (
                            f"Forbidden import '{alias.name}' in {py_file}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert bad not in node.module.split("."), (
                        f"Forbidden import from '{node.module}' in {py_file}"
                    )


def test_lesion_dice_undefined_without_gt_lesion() -> None:
    """A GT without lesion pixels must give lesion_dice=None, never an empty-vs-empty 1.0."""
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[4:16, 4:16] = 1
    leaf = gt >= 1
    no_lesion = np.zeros_like(leaf)

    res = evaluate_mask_pair(leaf, no_lesion, gt, status="ok")
    assert res.lesion_dice is None
    assert res.leaf_dice == 1.0
    assert res.ratio_abs_err_pp == 0.0

    fp = no_lesion.copy()
    fp[5:7, 5:7] = True
    res_fp = evaluate_mask_pair(leaf, fp, gt, status="ok")
    assert res_fp.lesion_dice is None
    assert res_fp.ratio_abs_err_pp > 0.0  # false positives still show up in MAE

    res_fail = evaluate_mask_pair(leaf, no_lesion, gt, status="no_leaf")
    assert res_fail.failed is True
    assert res_fail.lesion_dice is None
    assert res_fail.ratio_abs_err_pp == 100.0

    gt_les = gt.copy()
    gt_les[8:10, 8:10] = 2
    res_fail_les = evaluate_mask_pair(leaf, no_lesion, gt_les, status="no_leaf")
    assert res_fail_les.lesion_dice == 0.0


def test_defined_lesion_dice_helpers() -> None:
    """None entries are dropped with their groups; paired drops when either side is None."""
    vals, groups = defined_lesion_dice([0.5, None, 0.7], ["a", "b", "c"])
    assert vals == [0.5, 0.7]
    assert groups == ["a", "c"]

    a, b, g = paired_defined_lesion_dice([0.5, None, 0.7], [0.4, 0.3, None], ["a", "b", "c"])
    assert (a, b, g) == ([0.5], [0.4], ["a"])

    with pytest.raises(ValueError, match="Length mismatch"):
        defined_lesion_dice([0.5], ["a", "b"])
    with pytest.raises(ValueError, match="Length mismatch"):
        paired_defined_lesion_dice([0.5], [0.5, 0.1], ["a"])

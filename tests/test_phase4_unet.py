"""Phase 4 U-Net runner, training CLI, and gate evaluator unit tests (no torch)."""
from __future__ import annotations

import ast
import importlib.util
import json
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from leaftrace.core.pipeline import load_profile
from leaftrace.record import validate_record
from leaftrace.unet import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    UNET_INPUT_SIZE,
    UnetOnnxRunner,
    decode_unet_masks,
    preprocess_unet_rgb,
    softmax_logits,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "tools" / "phase4" / "train_unet_kaggle.py"
EVAL_SCRIPT = REPO_ROOT / "tools" / "phase4" / "eval_unet_gates.py"
MODEL_SHA = "0123456789abcdef" * 4


class FakeOrtSession:
    """Deterministic stand-in for onnxruntime.InferenceSession."""

    def __init__(self, logits: np.ndarray) -> None:
        self.logits = np.asarray(logits, dtype=np.float32)
        self.calls = 0
        self.last_feed: dict[str, np.ndarray] | None = None

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="logits")]

    def run(self, output_names: list[str], input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        self.last_feed = input_feed
        return [self.logits]


def _logits_with_circle_and_lesion(
    *, lesion_box: tuple[int, int, int, int] | None = (110, 146, 90, 140)
) -> np.ndarray:
    """Background-low logits with a circular leaf and an optional lesion rectangle."""
    yy, xx = np.ogrid[:UNET_INPUT_SIZE, :UNET_INPUT_SIZE]
    leaf = (xx - 128) ** 2 + (yy - 128) ** 2 <= 90**2
    logits = np.zeros((1, 3, UNET_INPUT_SIZE, UNET_INPUT_SIZE), dtype=np.float32)
    logits[0, 0] = 2.0
    logits[0, 0][leaf] = -2.0
    logits[0, 1][leaf] = 3.0
    if lesion_box is not None:
        x0, x1, y0, y1 = lesion_box
        box = np.zeros_like(leaf)
        box[y0:y1, x0:x1] = True
        logits[0, 1][box] = -3.0
        logits[0, 2][box] = 5.0
    return logits


def _leaf_rgb(height: int = 300, width: int = 500) -> np.ndarray:
    rgb = np.full((height, width, 3), 30, dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    leaf = (xx - width // 2) ** 2 + (yy - height // 2) ** 2 <= (min(height, width) // 3) ** 2
    rgb[leaf] = (80, 140, 60)
    return rgb


def _runner(logits: np.ndarray | None = None) -> UnetOnnxRunner:
    return UnetOnnxRunner(
        "fake_model.onnx",
        load_profile(),
        session=FakeOrtSession(_logits_with_circle_and_lesion() if logits is None else logits),
        model_sha=MODEL_SHA,
    )


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_preprocess_unet_rgb_shape_dtype_and_normalization() -> None:
    """Preprocessing must emit contiguous (1, 3, S, S) float32 NCHW ImageNet input."""
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    tensor = preprocess_unet_rgb(rgb)
    assert tensor.shape == (1, 3, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]

    expected = np.array(
        [(128.0 / 255.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)],
        dtype=np.float32,
    )
    for channel in range(3):
        assert tensor[0, channel] == pytest.approx(expected[channel], abs=1e-6)


def test_preprocess_unet_rgb_downscale_uses_integer_area() -> None:
    """Downscaling must reuse the shared integer area kernel used by the rule pipeline."""
    from leaftrace.core.int_area import resize_area_int

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    tensor = preprocess_unet_rgb(rgb, size=UNET_INPUT_SIZE)

    small = resize_area_int(rgb, UNET_INPUT_SIZE, UNET_INPUT_SIZE).astype(np.float32) / 255.0
    expected = (small - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(
        IMAGENET_STD, np.float32
    )
    assert np.allclose(tensor[0].transpose(1, 2, 0), expected, atol=1e-6)


def test_softmax_logits_stable_and_normalized() -> None:
    """Softmax must be numerically stable for large logits and sum to 1 per pixel."""
    logits = np.zeros((1, 3, 4, 5), dtype=np.float32)
    logits[0, 0] = 1000.0
    logits[0, 1] = -1000.0
    logits[0, 2] = 0.0
    probs = softmax_logits(logits)
    assert probs.shape == (3, 4, 5)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-6)
    assert np.all(probs[0] > 0.99)

    with pytest.raises(ValueError, match="classes"):
        softmax_logits(np.zeros((1, 2, 4, 4), dtype=np.float32))


def test_decode_unet_masks_nesting_confidence_and_upscale() -> None:
    """Decoded tiers must be nested, confidence in [0, 1], and upsample to work size."""
    rng = np.random.default_rng(11)
    raw = rng.random((3, 40, 72), dtype=np.float32)
    probs = raw / raw.sum(axis=0, keepdims=True)

    leaf, mask_lo, mask_mid, mask_hi, conf = decode_unet_masks(probs, 48, 96)
    assert leaf.shape == mask_lo.shape == mask_mid.shape == mask_hi.shape == (48, 96)
    assert conf.shape == (48, 96)
    assert all(m.dtype == np.bool_ for m in (leaf, mask_lo, mask_mid, mask_hi))
    assert np.all(mask_lo <= mask_mid)
    assert np.all(mask_mid <= mask_hi)
    assert np.all(mask_hi <= leaf)
    assert float(conf.min()) >= 0.0
    assert float(conf.max()) <= 1.0

    flat = np.zeros((3, 16, 16), dtype=np.float32)
    flat[0] = 0.01
    flat[1] = 0.01
    flat[2] = 0.98
    leaf_all, lo_all, mid_all, hi_all, _ = decode_unet_masks(flat, 16, 16)
    assert leaf_all.all() and mid_all.all() and lo_all.all() and hi_all.all()


def test_unet_runner_record_matches_32col_contract() -> None:
    """Injected-session analysis must emit a valid 32-column AnalysisResult + MaskTriplet."""
    runner = _runner()
    rgb = _leaf_rgb()
    result, triplet = runner.analyze_with_masks(rgb, file_path="sample/leaf.png")

    record = result.to_record_dict()
    validate_record(record)

    assert record["engine"] == "python_unet"
    assert record["leaf_method"] == "unet_3class"
    assert record["lesion_method"] == "unet_3class"
    assert record["model_sha"] == MODEL_SHA
    assert len(record["model_sha"]) == 64
    int(record["model_sha"], 16)
    assert record["params_hash"] == runner.profile.params_hash
    assert record["status"] == "ok"
    assert record["ratio_lo"] <= record["ratio_pct"] <= record["ratio_hi"]
    assert record["leaf_px"] > 0 and record["lesion_px"] > 0
    assert record["error_code"] == ""

    extra = json.loads(str(record["extra_json"]))
    for key in ("decode_resize_ms", "ort_infer_ms", "mean_confidence", "model_filename"):
        assert key in extra
    assert 0.0 <= float(extra["mean_confidence"]) <= 1.0
    assert extra["model_filename"] == "fake_model.onnx"

    work_rgb, leaf_mask, lesion_mask = triplet
    assert work_rgb.shape == rgb.shape
    assert leaf_mask.shape == rgb.shape[:2]
    assert lesion_mask.shape == rgb.shape[:2]
    assert np.all(lesion_mask <= leaf_mask)


def test_unet_runner_no_leaf_and_confidence_helper() -> None:
    """An all-background prediction must report no_leaf with null ratio and grade."""
    logits = np.zeros((1, 3, UNET_INPUT_SIZE, UNET_INPUT_SIZE), dtype=np.float32)
    logits[0, 0] = 8.0
    runner = _runner(logits)

    result, triplet, confidence = runner.analyze_with_confidence(_leaf_rgb())
    record = result.to_record_dict()
    validate_record(record)
    assert record["status"] == "no_leaf"
    assert record["ratio_pct"] is None
    assert record["ratio_lo"] is None
    assert record["ratio_hi"] is None
    assert record["grade"] is None
    assert record["leaf_px"] == 0
    assert triplet[1].sum() == 0
    assert confidence.shape == triplet[1].shape

    result2, triplet2 = runner.analyze_with_masks(_leaf_rgb())
    assert isinstance(triplet2, tuple) and len(triplet2) == 3
    assert result2.to_record_dict()["status"] == "no_leaf"


def test_unet_runner_decode_error_path() -> None:
    """Undecodable input must return status='error' with engine/model_sha intact."""
    runner = _runner()
    result = runner.analyze_image(b"not-an-image", display_path="bad.jpg")
    record = result.to_record_dict()
    validate_record(record)
    assert record["status"] == "error"
    assert record["error_code"] == "ERR_DECODE_FAILED"
    assert record["engine"] == "python_unet"
    assert record["model_sha"] == MODEL_SHA


def test_unet_runner_rejects_bad_model_sha() -> None:
    """model_sha must be a 64-char hex digest when injected."""
    with pytest.raises(ValueError, match="64-char"):
        UnetOnnxRunner("missing.onnx", load_profile(), session=FakeOrtSession(np.zeros(1)), model_sha="abc")


def test_train_script_parses_and_uses_verified_apis(tmp_path: Path) -> None:
    """The Kaggle trainer must compile and use the Context7-verified SMP/ONNX APIs."""
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TRAIN_SCRIPT))
    py_compile.compile(
        str(TRAIN_SCRIPT), cfile=str(tmp_path / "train_unet_kaggle.pyc"), doraise=True
    )

    assert '"tu-tf_mobilenetv3_small_100"' in source
    assert "timm-" not in source
    assert "dynamo=False" in source
    assert "opset_version=17" in source

    keywords = {
        keyword.arg
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg
    }
    assert "dynamo" in keywords
    assert "opset_version" in keywords
    assert "do_constant_folding" in keywords
    assert any(node.value == 17 for node in ast.walk(tree) if isinstance(node, ast.Constant))


def test_train_script_pure_helpers(tmp_path: Path) -> None:
    """Pure dataset helpers must work without torch installed."""
    from PIL import Image

    module = _load_module(TRAIN_SCRIPT, "phase4_train_unet_kaggle")

    mask_path = tmp_path / "mask.png"
    raw = np.zeros((8, 8), dtype=np.uint8)
    raw[0:3, 0:3] = 128
    raw[3:5, 3:5] = 255
    Image.fromarray(raw).save(mask_path)

    mask012 = module.load_mask_012(mask_path)
    assert mask012.dtype == np.uint8
    assert set(np.unique(mask012)) == {0, 1, 2}
    assert module.infer_full_from_mask(mask012) == 1

    healthy = np.zeros((8, 8), dtype=np.uint8)
    healthy[0:3, 0:3] = 1
    assert module.infer_full_from_mask(healthy) == 0

    rgb = np.full((12, 12, 3), 100, dtype=np.uint8)
    labels = np.ones((12, 12), dtype=np.uint8)
    rng = np.random.default_rng(3)
    aug_rgb, aug_mask = module.d4_augment(rgb, labels, rng)
    assert aug_rgb.shape == rgb.shape
    assert aug_mask.shape == labels.shape
    assert set(np.unique(aug_mask)).issubset({0, 1, 2})
    assert int(aug_rgb.min()) >= 0 and int(aug_rgb.max()) <= 255

    args = module.build_parser().parse_args(["--mode", "smoke"])
    assert args.mode == "smoke"
    assert args.epochs == 60
    assert args.batch_size == 16
    assert args.patience == 10
    assert args.lr == pytest.approx(3e-4)
    assert args.quantize_int8 is False


def test_train_script_discovery_skips_excluded_dirs(tmp_path: Path) -> None:
    """Sample discovery must honour exclude tokens and infer the ND-02 full flag."""
    from PIL import Image

    module = _load_module(TRAIN_SCRIPT, "phase4_train_discovery")
    for folder, name, has_lesion in (
        ("keep_ds", "keep", True),
        ("skip_me_relabel", "skip", False),
    ):
        folder_path = tmp_path / folder
        (folder_path / "images").mkdir(parents=True)
        (folder_path / "masks").mkdir()
        Image.fromarray(np.full((8, 8, 3), 90, dtype=np.uint8)).save(
            folder_path / "images" / f"{name}.png"
        )
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[0:2, 0:2] = 128
        if has_lesion:
            mask[2:4, 2:4] = 255
        Image.fromarray(mask).save(folder_path / "masks" / f"{name}.png")
        (folder_path / "mapping.csv").write_text(
            "work_image,expected_mask,split\n"
            f"{name}.png,{name}.png,train\n",
            encoding="utf-8",
        )

    everything = module.discover_samples(tmp_path)
    assert len(everything) == 2
    by_key = {s.key: s for s in everything}
    assert by_key["keep_ds/keep.png"].full == 1
    assert by_key["skip_me_relabel/skip.png"].full == 0

    filtered = module.discover_samples(tmp_path, exclude=("skip_me",))
    assert [s.key for s in filtered] == ["keep_ds/keep.png"]


def test_eval_script_blocks_sealed_paths() -> None:
    """_assert_safe_path must reject sealed, pending-seal and relabel paths."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates")
    train_module = _load_module(TRAIN_SCRIPT, "phase4_train_unet_gates_paths")

    for forbidden in (
        Path("D:/LeafTrace_sealed/anything.csv"),
        Path("D:/LeafTrace_work/phase1/test_manifest_pending_seal/manifest.csv"),
        Path("D:/LeafTrace_work/phase1/gimp_labeling/04_ds17_relabel_10_48h/mapping.csv"),
        Path("D:/LeafTrace_work/phase1/gimp_labeling/04_ds17_relabel"),
    ):
        with pytest.raises(PermissionError):
            module._assert_safe_path(forbidden)
        with pytest.raises(PermissionError):
            train_module.assert_safe_path(forbidden)

    module._assert_safe_path(Path("D:/LeafTrace_work/phase1/split_v1_dev.csv"))
    module._assert_safe_path(Path("D:/LeafTrace_work/phase1/gimp_labeling/03_ds17_val_20"))
    train_module.assert_safe_path(Path("D:/LeafTrace_work/phase1/gimp_labeling/02_ds16_train_20"))


def test_gate_c_verdict_structure_and_flags() -> None:
    """Gate C verdict must pass on non-zero Dice and flag soft failures explicitly."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_verdict")

    ok = module.gate_c_verdict(0.62, healthy_fp_rate=0.01, rule_lesion_dice=0.55)
    assert ok["passed"] is True
    assert ok["diagnostic_flags"] == []
    assert ok["unet_lesion_dice"] == 0.62
    assert ok["healthy_fp_max"] == 0.05

    zero = module.gate_c_verdict(0.0, healthy_fp_rate=0.01, rule_lesion_dice=0.5)
    assert zero["passed"] is False
    assert zero["diagnostic_flags"] == ["NOT_BETTER_THAN_PYTHON_RULE"]

    bad = module.gate_c_verdict(0.30, healthy_fp_rate=0.42, rule_lesion_dice=0.5)
    assert bad["passed"] is True
    assert bad["diagnostic_flags"] == [
        "HEALTHY_FP_ABOVE_5PCT",
        "NOT_BETTER_THAN_PYTHON_RULE",
    ]


def test_summarize_method_builds_comparison_block() -> None:
    """The method summary must carry Dice/MAE CIs, verdicts and Lin's CCC."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_summary")

    dices = [0.6, 0.5, 0.7, 0.8]
    errs = [2.0, 3.0, 1.0, 4.0]
    gt = [10.0, 20.0, 15.0, 25.0]
    pred = [12.0, 18.0, 14.0, 22.0]
    groups = ["leaf_a", "leaf_b", "leaf_c", "leaf_d"]

    out = module.summarize_method(dices, errs, gt, pred, groups, n_resamples=200)
    assert set(out) == {
        "lesion_dice",
        "lesion_dice_verdict",
        "ratio_mae_pp",
        "ratio_mae_verdict",
        "lins_ccc",
        "lesion_dice_n",
    }
    assert out["lesion_dice_n"] == 4
    assert out["lesion_dice"]["point"] == pytest.approx(0.65, abs=1e-4)
    assert out["ratio_mae_pp"]["point"] == pytest.approx(2.5, abs=1e-4)
    assert out["lesion_dice"]["ci_lo"] <= out["lesion_dice"]["point"] <= out["lesion_dice"]["ci_hi"]
    assert out["lesion_dice_verdict"] in {
        "PASS_CERTAIN",
        "PASS_BORDERLINE",
        "FAIL_BORDERLINE",
        "FAIL_CERTAIN",
    }
    assert isinstance(out["lins_ccc"], float)

    with pytest.raises(ValueError, match="empty"):
        module.summarize_method([], [], [], [], [], n_resamples=10)


def test_summarize_method_skips_undefined_lesion_dice_only() -> None:
    """None Dice (no GT lesion) leaves the Dice CI but stays in MAE and CCC."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_summary_none")

    out = module.summarize_method(
        [0.6, None, 0.8],
        [2.0, 4.0, 3.0],
        [10.0, 0.0, 20.0],
        [12.0, 4.0, 17.0],
        ["a", "b", "c"],
        n_resamples=50,
    )
    assert out["lesion_dice_n"] == 2
    assert out["lesion_dice"]["point"] == pytest.approx(0.7, abs=1e-4)
    assert out["ratio_mae_pp"]["point"] == pytest.approx(3.0, abs=1e-4)

    with pytest.raises(ValueError, match="undefined"):
        module.summarize_method([None], [0.0], [0.0], [0.0], ["a"], n_resamples=10)


def test_rule_predictions_reports_quantify_status() -> None:
    """The rule engine row must carry quantify_masks' status, like eval_phase3."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_rule_status")
    profile = load_profile()

    leafy = np.full((128, 128, 3), 200, dtype=np.uint8)
    leafy[16:112, 16:112] = (80, 140, 60)
    leaf, lesion, lab, status = module._rule_predictions(leafy, profile)
    assert leaf.shape == lesion.shape == lab.shape[:2]
    assert status == "ok"

    blank = np.full((128, 128, 3), 200, dtype=np.uint8)
    *_, blank_status = module._rule_predictions(blank, profile)
    assert blank_status == "no_leaf"


def test_eval_case_metrics_fair_failure_and_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule failures count as failures, no-lesion GT leaves Dice, baselines use U-Net-res GT."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_case_metrics_fair")

    # Case A: lesion on even rows of the left half. 25% at 100x100, but the
    # nearest 50x50 resize keeps only even rows, so 50% at U-Net resolution.
    gt_a = np.ones((100, 100), dtype=np.uint8)
    gt_a[0::2, :50] = 2
    # Case B: healthy leaf, no lesion pixel at all.
    gt_b = np.ones((100, 100), dtype=np.uint8)
    rgb = np.full((100, 100, 3), 120, dtype=np.uint8)
    cases = [
        {"key": "a.png", "leaf_id": "leaf_a", "rgb": rgb, "gt_012": gt_a},
        {"key": "b.png", "leaf_id": "leaf_b", "rgb": rgb, "gt_012": gt_b},
    ]

    unet_leaf = np.ones((50, 50), dtype=bool)
    lesion_a = np.zeros((50, 50), dtype=bool)
    lesion_a[:, :25] = True
    unet_out = [lesion_a, np.zeros((50, 50), dtype=bool)]

    class FakeRunner:
        def __init__(self) -> None:
            self.i = 0

        def analyze_with_masks(self, rgb: np.ndarray, **kwargs: object) -> object:
            lesion = unet_out[self.i]
            self.i += 1
            work = np.full((50, 50, 3), 120, dtype=np.uint8)
            return SimpleNamespace(status="ok"), (work, unet_leaf, lesion)

    rule_out = iter(
        [
            # Rule engine loses the leaf on case A -> quantify says no_leaf.
            (np.zeros((100, 100), dtype=bool), np.zeros((100, 100), dtype=bool), "no_leaf"),
            (np.ones((100, 100), dtype=bool), np.zeros((100, 100), dtype=bool), "ok"),
        ]
    )

    def fake_rule(rgb: np.ndarray, profile: object) -> tuple[Any, ...]:
        leaf, lesion, status = next(rule_out)
        return leaf, lesion, np.zeros((*leaf.shape, 3)), status

    monkeypatch.setattr(module, "_rule_predictions", fake_rule)
    out = module._eval_case_metrics(
        FakeRunner(), cases, profile=None, n_resamples=20, mean_ratio_ref=10.0
    )

    per_case = out["unet"]["per_case"]
    assert per_case[0]["gt_ratio_pct"] == pytest.approx(25.0)
    assert per_case[0]["gt_ratio_pct_unet_res"] == pytest.approx(50.0)
    assert per_case[0]["lesion_dice_auto_leaf"] == pytest.approx(1.0)
    # (2) healthy GT never scores an empty-vs-empty Dice of 1.0.
    assert per_case[1]["lesion_dice_auto_leaf"] is None
    assert out["unet"]["lesion_dice_n"] == 1
    assert out["unet"]["lesion_dice"]["point"] == pytest.approx(1.0)

    # (1) rule failure is penalised exactly like a U-Net failure.
    rule = out["comparison"]["python_rule"]
    assert out["comparison"]["python_rule_failed_count"] == 1
    assert rule["lesion_dice"]["point"] == pytest.approx(0.0)
    assert rule["ratio_mae_pp"]["point"] == pytest.approx(50.0)  # (100 + 0) / 2

    # (3) always_zero error uses the 50% U-Net-resolution GT, not the 25% original.
    zero = out["comparison"]["always_zero"]
    assert zero["ratio_mae_pp"]["point"] == pytest.approx(25.0)  # (50 + 0) / 2
    # fixed_mean uses the given training mean (10%), not the 25% mean of these cases.
    assert out["comparison"]["fixed_mean_ratio_used"] == pytest.approx(10.0)
    fixed = out["comparison"]["fixed_mean"]
    assert fixed["ratio_mae_pp"]["point"] == pytest.approx(25.0)  # (|50-10| + |0-10|) / 2
    assert set(out["paired_diffs"]) == {
        f"unet_minus_{name}_dice"
        for name in ("python_rule", "always_zero", "fixed_mean", "a_star_otsu")
    }


def test_train_mean_lesion_ratio_refuses_validation_labels(tmp_path: Path) -> None:
    from PIL import Image

    module = _load_module(EVAL_SCRIPT, "phase4_eval_train_mean")
    label_dir = tmp_path / "labels"
    (label_dir / "masks").mkdir(parents=True)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[:, :] = 128
    mask[:5, :] = 255  # 25% lesion
    Image.fromarray(mask).save(label_dir / "masks" / "a.png")
    header = "index,work_image,expected_mask,class,relpath,leaf_id,sha256,split\n"
    (label_dir / "mapping.csv").write_text(header + "01,a.png,a.png,c,r,l,,train\n", "utf-8")
    assert module.train_mean_lesion_ratio(label_dir) == (pytest.approx(25.0), 1)

    (label_dir / "mapping.csv").write_text(header + "01,a.png,a.png,c,r,l,,val\n", "utf-8")
    with pytest.raises(AssertionError, match="split=train"):
        module.train_mean_lesion_ratio(label_dir)
    with pytest.raises(PermissionError):
        module.train_mean_lesion_ratio(tmp_path / "03_ds17_val_20")


def _write_mask(path: Path, values: list[list[int]]) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(values, dtype=np.uint8)).save(path)


def _write_rgb(path: Path, size: tuple[int, int] = (8, 8)) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.full((size[0], size[1], 3), 90, dtype=np.uint8)
    Image.fromarray(rgb).save(path)


def test_train_manifest_csv_with_012_masks(tmp_path: Path) -> None:
    """manifest.csv + {0,1,2} masks load first; mapping.csv raw masks still work."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_manifest")

    package = tmp_path / "package"
    _write_rgb(package / "images" / "ds16_0001.png")
    _write_rgb(package / "images" / "ds18_0002.png")
    _write_mask(
        package / "masks" / "ds16_0001.png",
        [[0, 1, 1, 0], [0, 2, 2, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
    )
    _write_mask(
        package / "masks" / "ds18_0002.png",
        [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    )
    (package / "manifest.csv").write_text(
        "split,image,mask,full,source_type,source_leaf_id\n"
        "train,images/ds16_0001.png,masks/ds16_0001.png,1,ds16,leaf_a\n"
        "devval,images/ds18_0002.png,masks/ds18_0002.png,1,ds18_healthy,leaf_b\n",
        encoding="utf-8",
    )
    # A stray mapping.csv must be ignored when the root manifest exists.
    _write_rgb(package / "nested" / "images" / "x.png")
    _write_mask(package / "nested" / "masks" / "x.png", [[0, 128], [128, 255]])
    (package / "nested" / "mapping.csv").write_text(
        "work_image,expected_mask,split\nx.png,x.png,train\n", encoding="utf-8"
    )

    samples = module.discover_samples(package)
    assert [s.key for s in samples] == [
        "ds16/images/ds16_0001.png",
        "ds18_healthy/images/ds18_0002.png",
    ]
    assert [s.source_type for s in samples] == ["ds16", "ds18_healthy"]
    assert [s.split for s in samples] == ["train", "devval"]
    assert all(s.full == 1 for s in samples)
    assert samples[0].image == package / "images" / "ds16_0001.png"
    assert samples[0].mask == package / "masks" / "ds16_0001.png"

    diseased = module.load_mask_012(samples[0].mask)
    assert diseased.dtype == np.uint8
    assert set(np.unique(diseased)) == {0, 1, 2}
    assert module.has_lesion_pixels(samples[0].mask) is True
    assert module.has_lesion_pixels(samples[1].mask) is False

    # mapping.csv fallback with raw {0, 128, 255} manual masks.
    legacy = tmp_path / "legacy" / "ds16_folder"
    _write_rgb(legacy / "images" / "a.png")
    _write_mask(legacy / "masks" / "a.png", [[0, 128], [128, 255]])
    (legacy / "mapping.csv").write_text(
        "work_image,expected_mask,split\na.png,a.png,val\n", encoding="utf-8"
    )
    legacy_samples = module.discover_samples(tmp_path / "legacy")
    assert len(legacy_samples) == 1
    assert legacy_samples[0].split == "devval"
    assert legacy_samples[0].full == 1
    assert set(np.unique(module.load_mask_012(legacy_samples[0].mask))) == {0, 1, 2}

    # Antialiased / mixed values must be rejected, never guessed.
    bad = tmp_path / "bad.png"
    _write_mask(bad, [[0, 77], [128, 255]])
    with pytest.raises(ValueError, match="invalid values"):
        module.load_mask_012(bad)
    mixed = tmp_path / "mixed.png"
    _write_mask(mixed, [[0, 1], [128, 255]])
    with pytest.raises(ValueError, match="invalid values"):
        module.load_mask_012(mixed)


def test_train_dataset_augmentation_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-epoch augmentation must be reproducible from (seed, epoch, index)."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_augment")

    image = tmp_path / "a.png"
    mask = tmp_path / "a_mask.png"
    _write_rgb(image)
    _write_mask(mask, [[0, 1], [1, 2]])
    sample = module.Sample(key="k", image=image, mask=mask, split="train", full=1)

    dataset = module.LeafMaskDataset([sample], augment=True, seed=7)

    class FakeTorch:
        float32 = "float32"

        @staticmethod
        def from_numpy(arr: np.ndarray) -> np.ndarray:
            return np.array(arr, copy=True)

        @staticmethod
        def tensor(value: float, dtype: object = None) -> float:
            return float(value)

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)

    first = np.asarray(dataset.__getitem__(0)[0])
    second = np.asarray(dataset.__getitem__(0)[0])
    assert np.array_equal(first, second)

    dataset.set_epoch(1)
    third = np.asarray(dataset.__getitem__(0)[0])
    assert not np.array_equal(first, third)
    assert dataset.epoch == 1


def test_train_score_predictions_excludes_healthy_from_lesion_dice() -> None:
    """leak-free eval: only diseased GT samples feed lesion Dice; healthy ones feed FP."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_scores")

    gt = np.zeros((6, 8, 8), dtype=np.uint8)
    pred = np.zeros((6, 8, 8), dtype=np.uint8)
    full = np.ones(6, dtype=np.float32)

    # 0: diseased, perfect prediction.
    gt[0, 0:4, 0:4] = 1
    gt[0, 1:3, 1:3] = 2
    pred[0] = gt[0]
    # 1: diseased, lesion completely missed.
    gt[1, 0:4, 0:4] = 1
    gt[1, 1:3, 1:3] = 2
    pred[1, 0:4, 0:4] = 1
    # 2: healthy, clean prediction.
    gt[2, 0:6, 0:6] = 1
    pred[2, 0:6, 0:6] = 1
    # 3: healthy, false-positive lesion (9 of 36 leaf px = 25% > 1%).
    gt[3, 0:6, 0:6] = 1
    pred[3, 0:6, 0:6] = 1
    pred[3, 1:4, 1:4] = 2
    # 4: healthy, no leaf predicted at all.
    gt[4, 0:6, 0:6] = 1
    # 5: partially labelled (full=0), no lesion GT -> must not count as healthy FP.
    gt[5, 0:6, 0:6] = 1
    pred[5, 0:6, 0:6] = 1
    full[5] = 0.0

    scores = module.score_predictions(pred, gt, full)

    assert scores.n_lesion == 2
    assert scores.n_healthy == 3
    assert scores.healthy_fp == 2
    assert scores.lesion_scores == [pytest.approx(1.0), pytest.approx(0.0)]
    # Healthy empty-mask 1.0 Dice must not appear in the lesion scores.
    assert len(scores.lesion_scores) == 2
    assert float(np.mean(scores.lesion_scores)) == pytest.approx(0.5)


def test_eval_healthy_fp_counts_failures_as_fp(tmp_path: Path) -> None:
    """Failed healthy predictions count as both failed_count and fp_count (§7-1)."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_healthy_fp")

    class FakeRunner:
        def __init__(self, results: list[Any]) -> None:
            self._results = list(results)
            self._index = 0

        def analyze_image(self, path: object, **kwargs: object) -> object:
            result = self._results[self._index]
            self._index += 1
            return result

    results = [
        SimpleNamespace(status="ok", ratio_pct=0.5),
        SimpleNamespace(status="ok", ratio_pct=2.5),
        SimpleNamespace(status="error", ratio_pct=None),
        SimpleNamespace(status="no_leaf", ratio_pct=None),
    ]
    paths = [tmp_path / f"leaf_{i}.png" for i in range(len(results))]
    out = module._eval_healthy_fp(FakeRunner(results), paths)

    assert out["n"] == 4
    assert out["fp_count"] == 3
    assert out["failed_count"] == 2
    assert out["fp_rate"]["point"] == pytest.approx(0.75, abs=1e-4)
    assert out["fp_rate"]["ci_lo"] <= out["fp_rate"]["point"] <= out["fp_rate"]["ci_hi"]

    empty = module._eval_healthy_fp(FakeRunner([]), [])
    assert empty["n"] == 0
    assert empty["fp_rate"] is None


def test_run_gate_c_writes_json_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_gate_c must complete without KeyError and emit JSON + Markdown."""
    from PIL import Image

    module = _load_module(EVAL_SCRIPT, "phase4_eval_gate_c_e2e")

    val_dir = tmp_path / "val"
    (val_dir / "images").mkdir(parents=True)
    (val_dir / "masks").mkdir()
    rows = ["index,work_image,expected_mask,class,relpath,leaf_id,sha256,split"]
    for index, name in enumerate(("01_case.png", "02_case.png"), start=1):
        rgb = np.full((256, 256, 3), 200, dtype=np.uint8)
        rgb[40:216, 40:216] = (80, 140, 60)
        rgb[100:140, 100:140] = (145, 88, 42)
        Image.fromarray(rgb).save(val_dir / "images" / name)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[40:216, 40:216] = 128
        mask[100:140, 100:140] = 255
        Image.fromarray(mask).save(val_dir / "masks" / name)
        rows.append(f"{index:02d},{name},{name},Tomato___Bacterial_spot,r,leaf_{index},,val")
    (val_dir / "mapping.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Training labels with a 50% lesion leaf: fixed_mean must use this, not the
    # ~5.2% mean of the validation masks above.
    train_dir = tmp_path / "train"
    (train_dir / "masks").mkdir(parents=True)
    train_mask = np.zeros((256, 256), dtype=np.uint8)
    train_mask[40:216, 40:216] = 128
    train_mask[40:128, 40:216] = 255
    Image.fromarray(train_mask).save(train_dir / "masks" / "01_train.png")
    (train_dir / "mapping.csv").write_text(
        "index,work_image,expected_mask,class,relpath,leaf_id,sha256,split\n"
        "01,01_train.png,01_train.png,Tomato___Bacterial_spot,t,leaf_t,,train\n",
        encoding="utf-8",
    )

    runner = _runner()
    monkeypatch.setattr(module, "UnetOnnxRunner", lambda *args, **kwargs: runner)

    out_json = tmp_path / "out" / "gate_c_report.json"
    args = module.build_parser().parse_args(
        [
            "gate-c",
            "--model",
            "fake_model.onnx",
            "--val-dir",
            str(val_dir),
            "--out-json",
            str(out_json),
            "--healthy-limit",
            "0",
            "--n-resamples",
            "20",
            "--train-label-dir",
            str(train_dir),
        ]
    )
    assert module.run_gate_c(args) == 0

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["val_cases"] == 2
    assert report["comparison"]["fixed_mean_ratio_used"] == pytest.approx(50.0)
    assert report["comparison"]["fixed_mean_ratio_source"] == {
        "source": "train_labels",
        "dir": "train",
        "n": 1,
    }
    assert isinstance(report["comparison"]["python_rule"]["lesion_dice"]["point"], float)
    assert report["verdict"]["passed"] == (report["unet"]["lesion_dice"]["point"] > 0)
    assert set(report["paired_diffs"]) == {
        f"unet_minus_{name}_dice"
        for name in ("python_rule", "always_zero", "fixed_mean", "a_star_otsu")
    }

    md_path = out_json.with_suffix(".md")
    assert md_path.is_file()
    markdown = md_path.read_text(encoding="utf-8")
    assert "Gate C report" in markdown
    assert "| python_rule |" in markdown
    assert "healthy FP rate" in markdown


def test_bench_quant_runs_without_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """bench-quant must build its synthetic 256x256 RGB input when --image is omitted."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_bench")
    seen: list[tuple[int, ...]] = []

    def fake_bench(label: str, path: Path, feed: np.ndarray, warmup: int, repeats: int) -> dict:
        seen.append(tuple(feed.shape))
        ms = 10.0 if label == "fp32" else 20.0
        return {
            "tag": label,
            "model": path.name,
            "size_mb": 4.0,
            "p50_ms": ms,
            "p95_ms": ms,
            "mean_ms": ms,
        }

    monkeypatch.setattr(module, "_bench_model", fake_bench)
    out_json = tmp_path / "bench.json"
    args = SimpleNamespace(
        fp32=str(tmp_path / "fp32.onnx"),
        int8=str(tmp_path / "int8.onnx"),
        image=None,
        warmup=1,
        repeats=1,
        out_json=str(out_json),
    )

    assert module.run_bench_quant(args) == 0
    assert seen == [(1, 3, 256, 256), (1, 3, 256, 256)]
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["input_shape"] == [1, 3, 256, 256]


# ---------------------------------------------------------------------------
# Phase 4 step 3-B: real-photo checkpoint selection, epochs_run, Gate B seeding
# ---------------------------------------------------------------------------


def _rec(epoch: int, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "epoch": epoch,
        "val_loss": 0.30,
        "val_lesion_dice": 0.60,
        "val_leaf_dice": 0.95,
        "real_n": 5,
        "real_lesion_dice": 0.40,
        "real_ratio_mae_pp": 10.0,
        "devval_healthy_fp_rate": 0.02,
        "devval_healthy_n": 51,
    }
    base.update(overrides)
    return base


def test_should_replace_best_mcid_and_tiebreak_order() -> None:
    """Real Dice decides at >= MCID 0.02; ties fall to MAE, healthy FP, val_loss, epoch."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_select_tie")
    replace = module.should_replace_best
    cur = _rec(10)

    assert replace(None, cur) is True
    # Clear wins and losses beyond the MCID.
    assert replace(cur, _rec(11, real_lesion_dice=0.42)) is True
    assert replace(cur, _rec(11, real_lesion_dice=0.38, real_ratio_mae_pp=1.0)) is False
    assert replace(cur, _rec(11, real_lesion_dice=0.45, real_ratio_mae_pp=30.0)) is True

    # |delta| < 0.02 -> tie: lower ratio MAE wins even with slightly lower Dice.
    assert replace(cur, _rec(11, real_lesion_dice=0.39, real_ratio_mae_pp=8.0)) is True
    assert replace(cur, _rec(11, real_lesion_dice=0.415, real_ratio_mae_pp=12.0)) is False
    # Equal MAE -> lower healthy FP rate wins.
    assert replace(cur, _rec(11, real_lesion_dice=0.41, devval_healthy_fp_rate=0.01)) is True
    assert replace(cur, _rec(11, real_lesion_dice=0.41, devval_healthy_fp_rate=0.04)) is False
    # Equal MAE and FP -> lower val_loss wins.
    assert replace(cur, _rec(11, real_lesion_dice=0.405, val_loss=0.25)) is True
    assert replace(cur, _rec(11, real_lesion_dice=0.405, val_loss=0.35)) is False
    # Everything equal -> the later epoch wins, an earlier one does not.
    assert replace(cur, _rec(11)) is True
    assert replace(cur, _rec(9)) is False
    # Higher val Dice alone does not matter in real_dice mode within a tie.
    assert replace(cur, _rec(11, val_lesion_dice=0.9, val_loss=0.5)) is False


def test_should_replace_best_healthy_fp_gate() -> None:
    """Epochs above 5% healthy FP are rejected unless no valid epoch exists yet."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_select_fp")
    replace = module.should_replace_best
    valid = _rec(10, real_lesion_dice=0.40, devval_healthy_fp_rate=0.05)
    noisy = _rec(11, real_lesion_dice=0.70, devval_healthy_fp_rate=0.0784)

    assert replace(valid, noisy) is False
    # A passing candidate replaces a failing fallback even with lower Dice.
    assert replace(noisy, _rec(12, real_lesion_dice=0.10, devval_healthy_fp_rate=0.0)) is True
    # No valid epoch yet: the first candidate is still kept as a safety fallback,
    # and among failing ones the normal ranking applies.
    assert replace(None, noisy) is True
    assert replace(noisy, _rec(12, real_lesion_dice=0.80, devval_healthy_fp_rate=0.2)) is True
    assert replace(noisy, _rec(12, real_lesion_dice=0.30, devval_healthy_fp_rate=0.2)) is False
    # Custom thresholds are honoured.
    assert replace(valid, noisy, max_healthy_fp=0.10) is True
    # Within a widened MCID the +0.05 Dice is a tie and the worse MAE loses.
    tie = _rec(11, real_lesion_dice=0.45, real_ratio_mae_pp=11.0, devval_healthy_fp_rate=0.05)
    assert replace(valid, tie, mcid=0.10) is False
    assert replace(valid, tie) is True


def test_should_replace_best_val_dice_mode_and_metric_fallback() -> None:
    """val_dice mode keeps the v1 strict rule; real_dice falls back without ds16 devval."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_select_val")
    replace = module.should_replace_best
    cur = _rec(10, val_lesion_dice=0.60)

    assert replace(cur, _rec(11, val_lesion_dice=0.601), metric="val_dice") is True
    assert replace(cur, _rec(11, val_lesion_dice=0.60), metric="val_dice") is False
    # Health gate and real Dice are ignored in val_dice mode (v1 behaviour).
    assert replace(
        cur,
        _rec(11, val_lesion_dice=0.61, real_lesion_dice=0.0, devval_healthy_fp_rate=0.9),
        metric="val_dice",
    ) is True
    with pytest.raises(ValueError, match="select metric"):
        replace(cur, _rec(11), metric="bogus")

    assert module.resolve_select_metric("real_dice", 5) == ("real_dice", False)
    assert module.resolve_select_metric("real_dice", 0) == ("val_dice", True)
    assert module.resolve_select_metric("val_dice", 0) == ("val_dice", False)
    with pytest.raises(ValueError):
        module.resolve_select_metric("bogus", 5)


def test_train_progress_records_actual_epochs_on_early_stop(tmp_path: Path) -> None:
    """epochs_run must be the last epoch actually run (v1 bug wrote args.epochs)."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_epochs_run")
    max_epochs = 60
    patience = 3
    progress = module.TrainProgress(
        select_metric="real_dice", requested_metric="real_dice", real_n=5, patience=patience
    )
    val_curve = [0.50, 0.62, 0.61, 0.60, 0.59, 0.70, 0.71]
    real_curve = [0.30, 0.31, 0.45, 0.44, 0.43, 0.20, 0.21]
    # Epochs 4-5 tie with epoch 3 on real Dice (< 0.02) but have a worse MAE.
    mae_curve = [10.0, 10.0, 8.0, 9.0, 9.5, 10.0, 10.0]
    for epoch in range(max_epochs):
        record = _rec(
            epoch + 1,
            val_lesion_dice=val_curve[epoch],
            real_lesion_dice=real_curve[epoch],
            real_ratio_mae_pp=mae_curve[epoch],
        )
        progress.update(record)
        if progress.should_stop:
            break

    assert progress.epochs_run == 5
    assert progress.best_val_epoch == 2
    assert progress.selected is not None and progress.selected["epoch"] == 3

    report = module.build_train_report(
        progress, max_epochs=max_epochs, devval_full1_count=258, train_count=1000,
        out_dir=tmp_path,
    )
    assert report["epochs_run"] == 5
    assert report["epochs_run"] < max_epochs
    assert report["epochs_max"] == max_epochs
    assert report["early_stopped"] is True
    assert report["best_devval_lesion_dice"] == pytest.approx(0.62)
    selection = report["selection"]
    assert selection["metric"] == "real_dice"
    assert selection["real_n"] == 5
    assert selection["best_epoch"] == 3
    assert selection["best_real_lesion_dice"] == pytest.approx(0.45)
    assert selection["best_devval_lesion_dice"] == pytest.approx(0.61)
    assert selection["devval_healthy_fp_rate"] == pytest.approx(0.02)
    assert selection["healthy_gate_passed"] is True
    assert selection["best_val_dice_epoch"] == 2
    assert report["best_val_dice_pt"].endswith("best_val_dice.pt")
    assert report["last_pt"].endswith("last.pt")

    # Full run without early stop records the real final epoch, not more.
    full = module.TrainProgress(select_metric="val_dice", patience=100)
    for epoch in range(4):
        full.update(_rec(epoch + 1, val_lesion_dice=0.5 + 0.01 * epoch))
    done = module.build_train_report(
        full, max_epochs=4, devval_full1_count=1, train_count=1, out_dir=tmp_path
    )
    assert done["epochs_run"] == 4
    assert done["early_stopped"] is False

    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    assert '"epochs_run": args.epochs' not in source
    assert "build_train_report(" in source


def test_train_progress_resume_state_roundtrip() -> None:
    """Progress state survives last.pt and v1-layout checkpoints load too."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_resume")
    progress = module.TrainProgress(select_metric="real_dice", real_n=5, patience=10)
    progress.update(_rec(1, val_lesion_dice=0.5, real_lesion_dice=0.3))
    progress.update(_rec(2, val_lesion_dice=0.4, real_lesion_dice=0.5))

    restored = module.TrainProgress(select_metric="real_dice", real_n=5, patience=10)
    restored.load_checkpoint({"progress": progress.state_dict(), "ep": 99, "best": 0.0})
    assert restored.state_dict() == progress.state_dict()
    assert restored.selected["epoch"] == 2

    legacy = module.TrainProgress(select_metric="val_dice", patience=10)
    legacy.load_checkpoint({"ep": 54, "best": 0.71, "bad": 10})
    assert (legacy.epochs_run, legacy.best_val, legacy.bad) == (54, 0.71, 10)


def test_real_subset_metrics_and_sample_tag(tmp_path: Path) -> None:
    """Only ds16 full=1 items feed real Dice/MAE; healthy GT feeds MAE but not Dice."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_real_subset")

    gt = np.zeros((4, 4, 10), dtype=np.uint8)
    pred = np.zeros_like(gt)
    full = np.ones(4, dtype=np.float32)
    # 0: ds16 diseased, perfect (ratio 20% vs 20%).
    gt[0, :, :] = 1
    gt[0, :, 0:2] = 2
    pred[0] = gt[0]
    # 1: ds16 diseased, lesion missed (ratio 0% vs 50%).
    gt[1, :, :] = 1
    gt[1, :, 0:5] = 2
    pred[1, :, :] = 1
    # 2: ds16 healthy GT with 10% predicted lesion -> MAE only.
    gt[2, :, :] = 1
    pred[2, :, :] = 1
    pred[2, :, 0:1] = 2
    # 3: synthetic diseased, ignored by the real subset.
    gt[3, :, :] = 1
    gt[3, :, 0:3] = 2

    rows = module.per_sample_scores(pred, gt, full)
    assert rows[0]["lesion_dice"] == pytest.approx(1.0)
    assert rows[1]["lesion_dice"] == pytest.approx(0.0)
    assert rows[2]["lesion_dice"] is None
    assert rows[1]["ratio_err_pp"] == pytest.approx(50.0)
    assert rows[2]["ratio_err_pp"] == pytest.approx(10.0)

    tags = ["ds16", "ds16", "ds16", "ds18_synth"]
    real = module.summarize_real_subset(rows, tags)
    assert real["real_n"] == 3
    assert real["real_lesion_dice"] == pytest.approx(0.5)
    assert real["real_ratio_mae_pp"] == pytest.approx(20.0)

    none = module.summarize_real_subset(rows, ["ds18"] * 4)
    assert none == {"real_n": 0, "real_lesion_dice": None, "real_ratio_mae_pp": None}
    with pytest.raises(ValueError, match="mismatch"):
        module.summarize_real_subset(rows, ["ds16"])

    sample = module.Sample
    assert module.sample_tag(sample("k", tmp_path, tmp_path, "devval", 1, "ds16")) == "ds16"
    assert module.sample_tag(sample("k", tmp_path, tmp_path, "devval", 1, "DS18_healthy")) == (
        "ds18_healthy"
    )
    assert module.sample_tag(sample("02_ds16_train_20/a.png", tmp_path, tmp_path, "devval", 1)) == (
        "ds16"
    )
    assert module.sample_tag(sample("other/a.png", tmp_path, tmp_path, "devval", 1)) == ""


class _FT:
    """Tiny numpy-backed tensor stand-in for evaluate()."""

    def __init__(self, arr: Any) -> None:
        self.a = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.a.shape

    def to(self, *_args: object, **_kwargs: object) -> _FT:
        return self

    def cpu(self) -> _FT:
        return self

    def numpy(self) -> np.ndarray:
        return self.a

    def any(self) -> bool:
        return bool(self.a.any())

    def __gt__(self, other: float) -> _FT:
        return _FT(self.a > other)

    def __getitem__(self, mask: _FT) -> _FT:
        return _FT(self.a[mask.a])


def test_evaluate_aligns_real_tags_across_batches_and_full_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evaluate() must keep tags aligned when batches skip full=0 items."""
    import contextlib

    module = _load_module(TRAIN_SCRIPT, "phase4_train_eval_tags")
    fake_torch = SimpleNamespace(
        no_grad=contextlib.nullcontext,
        argmax=lambda x, dim: _FT(np.argmax(x.a, axis=dim)),
    )
    monkeypatch.setattr(module, "_torch", lambda: fake_torch)
    monkeypatch.setattr(module, "nd02_loss", lambda *a: SimpleNamespace(item=lambda: 0.5))

    def logits_for(label: np.ndarray) -> np.ndarray:
        out = np.zeros((3, *label.shape), dtype=np.float32)
        for cls in range(3):
            out[cls][label == cls] = 5.0
        return out

    diseased = np.ones((4, 4), dtype=np.uint8)
    diseased[0:2, 0:2] = 2
    healthy = np.ones((4, 4), dtype=np.uint8)
    leaf_only = np.ones((4, 4), dtype=np.uint8)
    # items: 0 synth (full=0), 1 ds16 perfect, 2 ds16 missed | 3 ds18 healthy, 4 ds16 perfect
    gts = [diseased, diseased, diseased, healthy, diseased]
    preds = [diseased, diseased, leaf_only, healthy, diseased]
    fulls = [0.0, 1.0, 1.0, 1.0, 1.0]
    tags = ["ds18_synth", "ds16", "ds16", "ds18_healthy", "ds16"]
    batches = []
    for lo, hi in ((0, 3), (3, 5)):
        batches.append(
            (
                _FT(np.stack([logits_for(p) for p in preds[lo:hi]])),
                _FT(np.stack(gts[lo:hi]).astype(np.int64)),
                _FT(np.asarray(fulls[lo:hi], dtype=np.float32)),
            )
        )

    class _Model:
        def eval(self) -> None:
            return None

        def __call__(self, images: _FT) -> _FT:
            return images

    metrics = module.evaluate(_Model(), batches, "cpu", only_full=True, tags=tags)
    assert metrics.n == 4
    assert metrics.real_n == 3
    assert metrics.real_lesion_dice == pytest.approx(2.0 / 3.0)
    assert metrics.real_ratio_mae_pp == pytest.approx(25.0 / 3.0)
    assert metrics.n_healthy == 1
    assert metrics.devval_healthy_fp_rate == pytest.approx(0.0)
    record = module.epoch_record(7, metrics)
    assert record["epoch"] == 7 and record["real_n"] == 3

    plain = module.evaluate(_Model(), batches, "cpu", only_full=True)
    assert plain.real_n == 0 and plain.real_lesion_dice is None
    assert plain.lesion_dice == pytest.approx(metrics.lesion_dice)


def test_set_seed_is_reproducible_without_torch() -> None:
    """set_seed must reseed random/NumPy and seed an injected torch module."""
    import random

    module = _load_module(TRAIN_SCRIPT, "phase4_train_set_seed")

    def draw() -> tuple[float, float]:
        return random.random(), float(np.random.random())

    module.set_seed(123, torch_module=None)
    first = draw()
    random.seed(999)
    np.random.seed(999)
    module.set_seed(123, torch_module=None)
    assert draw() == first

    calls: list[tuple[str, int]] = []
    fake = SimpleNamespace(
        manual_seed=lambda s: calls.append(("manual_seed", s)),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            manual_seed_all=lambda s: calls.append(("cuda", s)),
        ),
    )
    info = module.set_seed(7, torch_module=fake)
    assert info == {"seed": 7, "torch_seeded": True}
    assert calls == [("manual_seed", 7), ("cuda", 7)]


class _FakeDetTorch:
    """torch stand-in exposing the determinism flags Gate B toggles."""

    def __init__(self) -> None:
        self.backends = SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True))
        self._det = False
        self._warn = False
        self.seeds: list[int] = []
        self.cuda = SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
        self.optim = SimpleNamespace(AdamW=lambda params, lr: SimpleNamespace(
            zero_grad=lambda set_to_none=True: None, step=lambda: None
        ))

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def are_deterministic_algorithms_enabled(self) -> bool:
        return self._det

    def is_deterministic_algorithms_warn_only_enabled(self) -> bool:
        return self._warn

    def use_deterministic_algorithms(self, mode: bool, *, warn_only: bool = False) -> None:
        self._det = bool(mode)
        self._warn = bool(warn_only)


def test_run_gate_b_is_seeded_deterministic_and_restores_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate B reseeds before building the model, honours --gate-b-steps and restores flags."""
    import random

    module = _load_module(TRAIN_SCRIPT, "phase4_train_gate_b_seed")
    fake_torch = _FakeDetTorch()
    events: list[str] = []
    seen_steps: list[int] = []

    samples = [
        module.Sample(key=f"s{i:02d}", image=tmp_path / "x.png", mask=tmp_path / "m.png",
                      split="train", full=1)
        for i in range(40)
    ]
    monkeypatch.setattr(module, "_torch", lambda: fake_torch)
    monkeypatch.setattr(module, "discover_samples", lambda *a, **k: samples)
    monkeypatch.setattr(module, "has_lesion_pixels", lambda path: True)
    monkeypatch.setattr(module, "_device", lambda: "cpu")
    original_set_seed = module.set_seed

    def recording_set_seed(seed: int, **kwargs: object) -> dict[str, object]:
        events.append("set_seed")
        return original_set_seed(seed, **kwargs)

    monkeypatch.setattr(module, "set_seed", recording_set_seed)

    class _Model:
        def to(self, device: object) -> _Model:
            return self

        def parameters(self) -> list[object]:
            return []

        def train(self) -> None:
            return None

        def __call__(self, images: object) -> object:
            return images

    def fake_build_model(*, pretrained: bool, **_backbone: object) -> _Model:
        assert pretrained is False
        assert fake_torch.backends.cudnn.deterministic is True
        assert fake_torch.backends.cudnn.benchmark is False
        assert fake_torch.are_deterministic_algorithms_enabled() is True
        events.append("build_model")
        return _Model()

    monkeypatch.setattr(module, "build_model", fake_build_model)
    batch = (_FT(np.zeros(1)), _FT(np.zeros(1)), _FT(np.ones(1)))
    monkeypatch.setattr(module, "_make_loader", lambda pool, **kw: [batch] * 4)

    def fake_loss(*_a: object) -> SimpleNamespace:
        seen_steps.append(1)
        value = random.random() * 0.01
        return SimpleNamespace(backward=lambda: None, item=lambda: value)

    monkeypatch.setattr(module, "nd02_loss", fake_loss)

    def fake_evaluate(*_a: object, **_k: object) -> object:
        return module.EvalMetrics(
            loss=0.05, leaf_dice=0.99, lesion_dice=0.86 + float(np.random.random()) * 0.01,
            n=32, n_lesion=32,
        )

    monkeypatch.setattr(module, "evaluate", fake_evaluate)

    def args(seed: int, **extra: object) -> SimpleNamespace:
        base: dict[str, object] = {
            "out_dir": str(tmp_path / "out"),
            "data_root": str(tmp_path),
            "exclude": [],
            "dev_fraction": 0.0,
            "seed": seed,
            "batch_size": 16,
            "num_workers": 0,
        }
        base.update(extra)
        return SimpleNamespace(**base)

    first = module.run_gate_b(args(module.SEED, gate_b_steps=7))
    random.seed(1)
    np.random.seed(1)
    second = module.run_gate_b(args(module.SEED, gate_b_steps=7))
    other = module.run_gate_b(args(module.SEED + 1, gate_b_steps=7))

    assert events.index("set_seed") < events.index("build_model")
    assert events.count("set_seed") == events.count("build_model") == 3
    assert fake_torch.seeds == [module.SEED, module.SEED, module.SEED + 1]
    for key in ("final_loss", "lesion_dice", "steps", "passed"):
        assert first[key] == second[key]
    assert first["final_loss"] != other["final_loss"]
    assert first["steps"] == first["steps_requested"] == 7
    assert first["seed"] == module.SEED
    assert first["deterministic_kernels"] is True
    assert first["steps_v1"] == 120
    assert (first["backbone"], first["arch"], first["encoder"]) == (
        "b1", "unet", module.ENCODER_NAME
    )
    # Flags are restored so a following train stage runs as before.
    assert fake_torch.backends.cudnn.deterministic is False
    assert fake_torch.backends.cudnn.benchmark is True
    assert fake_torch.are_deterministic_algorithms_enabled() is False

    # Callers without gate_b_steps (older Namespace) get the documented default.
    seen_steps.clear()
    default = module.run_gate_b(args(module.SEED))
    assert default["steps"] == module.GATE_B_STEPS == 200
    assert len(seen_steps) == 200
    report = json.loads((tmp_path / "out" / "gate_b_report.json").read_text(encoding="utf-8"))
    assert report["steps"] == 200

    with pytest.raises(ValueError, match="gate-b-steps"):
        module.run_gate_b(args(module.SEED, gate_b_steps=-1))


def test_train_cli_new_options_and_history_layout(tmp_path: Path) -> None:
    """New CLI options keep v1 calls valid; history rows match the header."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_cli_new")
    parser = module.build_parser()

    legacy = parser.parse_args(
        ["--data-root", "d", "--out-dir", "o", "--mode", "all", "--quantize-int8"]
    )
    assert legacy.select_metric == "real_dice"
    assert legacy.select_mcid == pytest.approx(0.02)
    assert legacy.select_max_healthy_fp == pytest.approx(0.05)
    assert legacy.gate_b_steps == 200
    assert legacy.export_ckpt == "best"
    custom = parser.parse_args(
        ["--select-metric", "val_dice", "--gate-b-steps", "160", "--export-ckpt", "last"]
    )
    assert (custom.select_metric, custom.gate_b_steps, custom.export_ckpt) == (
        "val_dice", 160, "last"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["--select-metric", "loss"])

    assert module.export_artifact_names("best")["onnx"] == "leaftrace_unet.onnx"
    assert module.export_artifact_names("best")["manifest"] == "MODEL_MANIFEST.json"
    alt = module.export_artifact_names("best_val_dice")
    assert alt["checkpoint"] == "best_val_dice.pt"
    assert alt["onnx"] == "leaftrace_unet_best_val_dice.onnx"
    assert alt["manifest"] == "MODEL_MANIFEST_best_val_dice.json"

    row = module.history_row(
        _rec(3, real_lesion_dice=None, real_ratio_mae_pp=None, real_n=0),
        train_loss=0.123456789, lr=1e-4, elapsed_s=1.234, val_improved=True, replaced=False,
    )
    assert len(row) == len(module.HISTORY_COLUMNS)
    named = dict(zip(module.HISTORY_COLUMNS, row, strict=True))
    assert named["real_lesion_dice"] == ""
    assert named["best_val_dice_saved"] == 1 and named["best_saved"] == 0
    assert list(module.HISTORY_COLUMNS[:7]) == [
        "epoch", "train_loss", "val_loss", "val_lesion_dice", "val_leaf_dice", "lr", "elapsed_s"
    ]

    history = tmp_path / "train_history.csv"
    assert module._prepare_history(history, resume=True) is True
    history.write_text("epoch,train_loss,val_loss\n1,0.5,0.4\n", encoding="utf-8")
    assert module._prepare_history(history, resume=False) is True
    assert module._prepare_history(history, resume=True) is True
    assert (tmp_path / "train_history.prev.csv").is_file()
    history.write_text(",".join(module.HISTORY_COLUMNS) + "\n", encoding="utf-8")
    assert module._prepare_history(history, resume=True) is False


def test_gate_c_reads_optional_manifest_selection(tmp_path: Path) -> None:
    """Gate C picks up a manifest selection block and tolerates manifests without one."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_selection")
    model = tmp_path / "leaftrace_unet.onnx"

    assert module._load_manifest_selection(model) is None
    (tmp_path / "MODEL_MANIFEST.json").write_text(
        json.dumps({"model": "leaftrace_unet.onnx", "sha256": MODEL_SHA}), encoding="utf-8"
    )
    assert module._load_manifest_selection(model) is None

    selection = {
        "metric": "real_dice",
        "real_n": 5,
        "best_epoch": 44,
        "best_real_lesion_dice": 0.41,
        "best_devval_lesion_dice": 0.70,
        "devval_healthy_fp_rate": 0.02,
    }
    (tmp_path / "MODEL_MANIFEST.json").write_text(
        json.dumps(
            {
                "model": "leaftrace_unet.onnx",
                "sha256": MODEL_SHA,
                "selection": selection,
                "checkpoint": {"file": "best.pt", "epoch": 44},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "MODEL_MANIFEST_last.json").write_text(
        json.dumps(
            {"model": "leaftrace_unet_last.onnx", "sha256": "f" * 64,
             "selection": {**selection, "best_epoch": 54},
             "checkpoint": {"file": "last.pt", "epoch": 54}}
        ),
        encoding="utf-8",
    )
    loaded = module._load_manifest_selection(model)
    assert loaded is not None
    assert loaded["best_epoch"] == 44
    assert loaded["manifest_sha256"] == MODEL_SHA
    assert loaded["checkpoint"]["file"] == "best.pt"
    last = module._load_manifest_selection(tmp_path / "leaftrace_unet_last.onnx")
    assert last is not None and last["checkpoint"]["file"] == "last.pt"

    md = tmp_path / "gate_c_report.md"
    report = {
        "ts_utc": "t",
        "model": {"file": model.name, "sha256": MODEL_SHA},
        "val_cases": 0,
        "healthy_val_count": 0,
        "unet": {
            "lesion_dice": {"point": 0.5, "ci_lo": 0.4, "ci_hi": 0.6},
            "ratio_mae_pp": {"point": 3.0},
            "lins_ccc": 0.8,
        },
        "comparison": {},
        "verdict": {"passed": True, "diagnostic_flags": []},
        "selection": {**loaded, "manifest_sha_match": True},
    }
    module._write_markdown(md, report)
    text = md.read_text(encoding="utf-8")
    assert "checkpoint selection: metric=real_dice best_epoch=44" in text
    assert "manifest sha256 matches model: True" in text
    del report["selection"]
    module._write_markdown(md, report)
    assert "checkpoint selection" not in md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 5 preflight: 384/512 and dynamic H/W ONNX export + runner input shape
# ---------------------------------------------------------------------------


def test_export_sizes_parse_and_multiple_of_32() -> None:
    """--export-sizes parses to unique multiples of 32; v1 default stays 256 only."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_sizes")

    assert module.parse_export_sizes(None) == (256,)
    assert module.parse_export_sizes("") == (256,)
    assert module.parse_export_sizes(None, default=384) == (384,)
    assert module.parse_export_sizes("256,384,512") == (256, 384, 512)
    assert module.parse_export_sizes(" 512 , 384,512,256 ") == (512, 384, 256)
    for bad in ("300", "0", "-32", "abc", "256,,384", "256,383"):
        with pytest.raises(ValueError):
            module.parse_export_sizes(bad)
    with pytest.raises(TypeError):
        module.validate_export_size(True)
    assert module.validate_export_size(" 512") == 512

    parser = module.build_parser()
    legacy = parser.parse_args(["--mode", "export"])
    assert legacy.export_sizes is None
    assert legacy.export_dynamic_hw is False
    multi = parser.parse_args(["--export-sizes", "256,384,512", "--export-dynamic-hw"])
    assert module.parse_export_sizes(multi.export_sizes) == (256, 384, 512)
    assert multi.export_dynamic_hw is True
    with pytest.raises(SystemExit):
        module.main(["--mode", "export", "--export-sizes", "256,300"])


def test_train_size_parse_default_and_validation() -> None:
    """--train-size defaults to 256 and rejects sizes that are not multiples of 32."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_train_size")

    parser = module.build_parser()
    assert parser.parse_args(["--mode", "train"]).train_size == 256
    assert parser.parse_args(["--train-size", "512"]).train_size == 512
    with pytest.raises(SystemExit):
        module.main(["--mode", "train", "--train-size", "300"])


def test_export_size_artifact_names_keep_v1_for_256() -> None:
    """256 keeps the v1 file names; 384/512/dynamic get their own suffixed set."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_names")

    assert module.export_size_artifact_names("best", 256) == module.export_artifact_names("best")
    n384 = module.export_size_artifact_names("best", 384)
    assert n384["onnx"] == "leaftrace_unet_384.onnx"
    assert n384["manifest"] == "MODEL_MANIFEST_384.json"
    assert n384["gate_d"] == "gate_d_report_384.json"
    assert n384["int8"] == "leaftrace_unet_384_int8.onnx"
    assert n384["int8_bench"] == "int8_bench_384.json"
    assert n384["checkpoint"] == "best.pt"
    n512 = module.export_size_artifact_names("best", 512)
    assert (n512["onnx"], n512["manifest"]) == (
        "leaftrace_unet_512.onnx",
        "MODEL_MANIFEST_512.json",
    )
    dyn = module.export_size_artifact_names("best", 256, dynamic_hw=True)
    assert (dyn["onnx"], dyn["manifest"]) == (
        "leaftrace_unet_dynhw.onnx",
        "MODEL_MANIFEST_dynhw.json",
    )
    last = module.export_size_artifact_names("last", 512)
    assert (last["checkpoint"], last["onnx"]) == ("last.pt", "leaftrace_unet_last_512.onnx")
    assert module.export_size_artifact_names("best", 384, base_size=384)["onnx"] == (
        "leaftrace_unet.onnx"
    )
    with pytest.raises(ValueError):
        module.export_size_artifact_names("best", 300)


class _FakeExportTorch:
    """Records torch.onnx.export calls and writes a placeholder model file."""

    float32 = "float32"

    def __init__(self, checkpoint: dict[str, object] | None = None) -> None:
        self.exports: list[dict[str, object]] = []
        self.checkpoint = checkpoint or {"model": {}, "ep": 7, "input_size": 256}
        self.onnx = SimpleNamespace(export=self._export)

    def zeros(self, *shape: int, dtype: object = None) -> SimpleNamespace:
        return SimpleNamespace(shape=tuple(shape), dtype=dtype)

    def load(self, path: object, **_: object) -> dict[str, object]:
        return dict(self.checkpoint)

    def _export(self, model: object, args: tuple[object, ...], path: str, **kwargs: object) -> None:
        self.exports.append({"shape": args[0].shape, "path": path, **kwargs})  # type: ignore[attr-defined]
        Path(path).write_bytes(f"onnx-{len(self.exports)}-{args[0].shape}".encode())  # type: ignore[attr-defined]


class _FakeModel:
    def eval(self) -> _FakeModel:
        return self

    def load_state_dict(self, state: object) -> None:
        return None


def test_export_onnx_fixed_and_dynamic_axes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Default export is the v1 fixed 256 call; sizes/dynamic only change shape and axes."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_onnx")
    fake = _FakeExportTorch()
    monkeypatch.setattr(module, "_torch", lambda: fake)

    module.export_onnx(_FakeModel(), tmp_path / "a.onnx")
    module.export_onnx(_FakeModel(), tmp_path / "b.onnx", input_size=384)
    module.export_onnx(_FakeModel(), tmp_path / "c.onnx", input_size=512, dynamic_hw=True)
    v1, fixed384, dyn = fake.exports
    for call in (v1, fixed384, dyn):
        assert call["opset_version"] == 17
        assert call["dynamo"] is False
        assert call["do_constant_folding"] is True
        assert call["input_names"] == ["input"]
        assert call["output_names"] == ["logits"]
    assert v1["shape"] == (1, 3, 256, 256) and v1["dynamic_axes"] is None
    assert fixed384["shape"] == (1, 3, 384, 384) and fixed384["dynamic_axes"] is None
    assert dyn["shape"] == (1, 3, 512, 512)
    assert dyn["dynamic_axes"] == {
        "input": {2: "height", 3: "width"},
        "logits": {2: "height", 3: "width"},
    }
    with pytest.raises(ValueError):
        module.export_onnx(_FakeModel(), tmp_path / "d.onnx", input_size=320 + 1)


def _patch_export_pipeline(
    module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[_FakeExportTorch, list[int]]:
    fake = _FakeExportTorch()
    gate_sizes: list[int] = []
    sample = module.Sample(
        key="ds16/a.png", image=tmp_path / "a.png", mask=tmp_path / "a_mask.png",
        split="train", full=1, source_type="ds16",
    )

    def fake_gate_d(model: object, onnx_path: Path, samples: list[Any], *, limit: int,
                    input_size: int) -> dict[str, object]:
        gate_sizes.append(input_size)
        return {"input_size": input_size, "n_images": len(samples), "max_abs_diff": 1e-6,
                "argmax_match_rate": 1.0, "passed": True, "per_image": []}

    def fake_bench(path: Path, *, input_size: int = 256, **_: object) -> dict[str, object]:
        return {"model": path.name, "input_size": input_size, "p50_ms": 10.0, "size_mb": 1.0}

    def fake_freeze(out_dir: Path) -> Path:
        path = out_dir / "pip_freeze.txt"
        path.write_text("", encoding="utf-8")
        return path

    monkeypatch.setattr(module, "_torch", lambda: fake)
    monkeypatch.setattr(module, "build_model", lambda pretrained, **_kw: _FakeModel())
    monkeypatch.setattr(module, "discover_samples", lambda root, exclude=(): [sample])
    monkeypatch.setattr(module, "split_train_dev", lambda s, **_: ([], list(s)))
    monkeypatch.setattr(module, "gate_d_parity", fake_gate_d)
    monkeypatch.setattr(module, "benchmark_onnx", fake_bench)
    monkeypatch.setattr(module, "_write_pip_freeze", fake_freeze)
    (tmp_path / "best.pt").write_bytes(b"ckpt")
    return fake, gate_sizes


def _export_args(module: Any, tmp_path: Path, *extra: str) -> Any:
    return module.build_parser().parse_args(
        ["--mode", "export", "--out-dir", str(tmp_path), "--data-root", str(tmp_path), *extra]
    )


def test_run_export_default_is_v1_single_256(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without the new flags export writes only the v1 256 file set and manifest layout."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_v1")
    fake, gate_sizes = _patch_export_pipeline(module, monkeypatch, tmp_path)

    manifest = module.run_export(_export_args(module, tmp_path))
    assert [c["shape"] for c in fake.exports] == [(1, 3, 256, 256)]
    assert fake.exports[0]["dynamic_axes"] is None
    assert gate_sizes == [256]
    assert manifest["model"] == "leaftrace_unet.onnx"
    assert manifest["input_size"] == 256
    for key in ("dynamic_hw", "trained_input_size", "input_shape", "bench_fp32_by_size"):
        assert key not in manifest
    produced = sorted(p.name for p in tmp_path.iterdir())
    assert produced == sorted(
        ["best.pt", "gate_d_report.json", "leaftrace_unet.onnx", "MODEL_MANIFEST.json",
         "pip_freeze.txt"]
    )


def test_run_export_multi_size_and_dynamic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """256,384,512 + dynamic H/W writes one manifest per file and Gate D per size."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_multi")
    fake, gate_sizes = _patch_export_pipeline(module, monkeypatch, tmp_path)

    first = module.run_export(
        _export_args(module, tmp_path, "--export-sizes", "256,384,512", "--export-dynamic-hw")
    )
    assert first["model"] == "leaftrace_unet.onnx"
    assert [c["shape"] for c in fake.exports] == [
        (1, 3, 256, 256), (1, 3, 384, 384), (1, 3, 512, 512), (1, 3, 256, 256)
    ]
    assert [c["dynamic_axes"] is not None for c in fake.exports] == [False, False, False, True]
    assert gate_sizes == [256, 384, 512, 256, 384, 512]

    m384 = json.loads((tmp_path / "MODEL_MANIFEST_384.json").read_text(encoding="utf-8"))
    assert m384["model"] == "leaftrace_unet_384.onnx"
    assert m384["input_size"] == 384
    assert m384["input_shape"] == [1, 3, 384, 384]
    assert m384["trained_input_size"] == 256 and m384["dynamic_hw"] is False
    assert m384["opset_version"] == 17
    m512 = json.loads((tmp_path / "MODEL_MANIFEST_512.json").read_text(encoding="utf-8"))
    assert (m512["model"], m512["gate_d"]["input_size"]) == ("leaftrace_unet_512.onnx", 512)
    dyn = json.loads((tmp_path / "MODEL_MANIFEST_dynhw.json").read_text(encoding="utf-8"))
    assert dyn["dynamic_hw"] is True
    assert dyn["input_shape"] == [1, 3, "height", "width"]
    assert sorted(dyn["gate_d"]["per_size"]) == ["256", "384", "512"]
    assert dyn["gate_d"]["passed"] is True
    v1 = json.loads((tmp_path / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    assert "dynamic_hw" not in v1 and v1["input_size"] == 256

    index = json.loads((tmp_path / "EXPORT_INDEX.json").read_text(encoding="utf-8"))
    assert [row["model"] for row in index["exports"]] == [
        "leaftrace_unet.onnx", "leaftrace_unet_384.onnx", "leaftrace_unet_512.onnx",
        "leaftrace_unet_dynhw.onnx",
    ]
    assert len({row["sha256"] for row in index["exports"]}) == 4
    for name in ("gate_d_report_384.json", "gate_d_report_512.json", "gate_d_report_dynhw.json"):
        assert (tmp_path / name).is_file()


class ShapedOrtSession(FakeOrtSession):
    """FakeOrtSession that also reports an ONNX input shape (fixed or symbolic)."""

    def __init__(self, logits: np.ndarray, shape: list[object]) -> None:
        super().__init__(logits)
        self.shape = shape

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input", shape=self.shape)]


def _square_logits(size: int) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    leaf = (xx - c) ** 2 + (yy - c) ** 2 <= (size * 90 // 256) ** 2
    logits = np.zeros((1, 3, size, size), dtype=np.float32)
    logits[0, 0] = 2.0
    logits[0, 0][leaf] = -2.0
    logits[0, 1][leaf] = 3.0
    box = np.zeros_like(leaf)
    box[c - size // 14 : c + size // 14, c - size // 10 : c + size // 10] = True
    logits[0, 1][box] = -3.0
    logits[0, 2][box] = 5.0
    return logits


@pytest.mark.parametrize(
    ("shape", "input_size", "expected"),
    [
        ([1, 3, 256, 256], None, (256, 256)),
        ([1, 3, 384, 384], None, (384, 384)),
        ([1, 3, 512, 512], None, (512, 512)),
        ([1, 3, "height", "width"], None, (256, 256)),
        ([1, 3, "height", "width"], 384, (384, 384)),
        (["batch", 3, None, None], 512, (512, 512)),
        ([1, 3, 384, 384], 384, (384, 384)),
    ],
)
def test_resolve_unet_input_hw_fixed_and_dynamic(
    shape: list[object], input_size: int | None, expected: tuple[int, int]
) -> None:
    """Fixed model inputs win; symbolic H/W use input_size (default 256)."""
    from leaftrace.unet import resolve_unet_input_hw

    session = ShapedOrtSession(np.zeros(1), shape)
    assert resolve_unet_input_hw(session, input_size) == expected


def test_resolve_unet_input_hw_rejects_bad_requests() -> None:
    """Non-multiples of 32, conflicting fixed sizes and bad ranks are rejected."""
    from leaftrace.unet import UNET_SIZE_MULTIPLE, resolve_unet_input_hw

    assert UNET_SIZE_MULTIPLE == 32
    dyn = ShapedOrtSession(np.zeros(1), [1, 3, "height", "width"])
    with pytest.raises(ValueError, match="multiple of 32"):
        resolve_unet_input_hw(dyn, 300)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_unet_input_hw(ShapedOrtSession(np.zeros(1), [1, 3, 384, 384]), 512)
    with pytest.raises(ValueError, match="4-D"):
        resolve_unet_input_hw(ShapedOrtSession(np.zeros(1), [3, 256, 256]))
    with pytest.raises(ValueError, match="channels"):
        resolve_unet_input_hw(ShapedOrtSession(np.zeros(1), [1, 1, 256, 256]))
    # v1 sessions without shape metadata keep the fixed 256 input.
    assert resolve_unet_input_hw(FakeOrtSession(np.zeros(1))) == (256, 256)


@pytest.mark.parametrize(
    ("shape", "input_size", "side"),
    [
        ([1, 3, 384, 384], None, 384),
        ([1, 3, 512, 512], None, 512),
        ([1, 3, "height", "width"], None, 256),
        ([1, 3, "height", "width"], 384, 384),
    ],
)
def test_unet_runner_feeds_model_input_size(
    shape: list[object], input_size: int | None, side: int
) -> None:
    """The runner resizes to the detected ONNX input size and keeps the 32-col record."""
    session = ShapedOrtSession(_square_logits(side), shape)
    runner = UnetOnnxRunner(
        "fake_model.onnx", load_profile(), session=session, model_sha=MODEL_SHA,
        input_size=input_size,
    )
    assert runner.input_hw == (side, side)
    rgb = _leaf_rgb(600, 800)
    result, triplet = runner.analyze_with_masks(rgb)

    assert session.last_feed is not None
    fed = session.last_feed["input"]
    assert fed.shape == (1, 3, side, side) and fed.dtype == np.float32
    record = result.to_record_dict()
    validate_record(record)
    assert record["status"] == "ok" and record["lesion_px"] > 0
    assert (record["work_w"], record["work_h"]) == (800, 600)
    assert triplet[1].shape == (600, 800)
    extra = json.loads(str(record["extra_json"]))
    if side == UNET_INPUT_SIZE:
        assert "unet_input_hw" not in extra
    else:
        assert extra["unet_input_hw"] == [side, side]


def test_unet_runner_v1_session_keeps_256_and_extra_layout() -> None:
    """A shape-less (v1) session is still fed 256x256 with the original extra keys."""
    runner = _runner()
    assert runner.input_hw == (UNET_INPUT_SIZE, UNET_INPUT_SIZE)
    result, _ = runner.analyze_with_masks(_leaf_rgb())
    session = runner._session
    assert isinstance(session, FakeOrtSession) and session.last_feed is not None
    assert session.last_feed["input"].shape == (1, 3, 256, 256)
    extra = json.loads(str(result.to_record_dict()["extra_json"]))
    assert "unet_input_hw" not in extra


def test_preprocess_unet_rgb_accepts_height_width_pair() -> None:
    """(h, w) sizes resize non-square; int sizes keep the square v1 behaviour."""
    rgb = np.full((600, 800, 3), 90, dtype=np.uint8)
    assert preprocess_unet_rgb(rgb, size=(384, 512)).shape == (1, 3, 384, 512)
    assert preprocess_unet_rgb(rgb, size=512).shape == (1, 3, 512, 512)
    small = np.full((100, 120, 3), 90, dtype=np.uint8)
    assert preprocess_unet_rgb(small, size=(384, 384)).shape == (1, 3, 384, 384)
    with pytest.raises(ValueError):
        preprocess_unet_rgb(rgb, size=0)
    with pytest.raises(ValueError):
        preprocess_unet_rgb(rgb, size=(0, 256))


def test_real_repeat_and_loss_options() -> None:
    """--real-repeat copies only ds16 full=1 rows; --loss maps to the two loss functions."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_stage2_opts")
    p = Path("x.png")
    samples = [
        module.Sample(key="a", image=p, mask=p, split="train", full=1, source_type="ds16"),
        module.Sample(key="b", image=p, mask=p, split="train", full=1, source_type="ds18"),
        module.Sample(key="c", image=p, mask=p, split="train", full=0, source_type="ds16"),
    ]
    assert module.repeat_real_samples(samples, 1) == samples
    assert module.repeat_real_samples(samples, 0) == samples
    out = module.repeat_real_samples(samples, 4)
    assert len(out) == 6
    assert [s.key for s in out[3:]] == ["a", "a", "a"]

    assert module.train_loss_fn("nd02") is module.nd02_loss
    assert module.train_loss_fn("focal_tversky") is module.focal_tversky_loss
    with pytest.raises(ValueError):
        module.train_loss_fn("dice")

    parser = module.build_parser()
    defaults = parser.parse_args(["--mode", "train"])
    assert defaults.loss == "nd02"
    assert defaults.real_repeat == 1
    custom = parser.parse_args(["--loss", "focal_tversky", "--real-repeat", "19"])
    assert (custom.loss, custom.real_repeat) == ("focal_tversky", 19)


def test_focal_tversky_penalises_missed_lesion_more() -> None:
    """Missing lesion pixels costs more than the same number of false lesion pixels."""
    torch = pytest.importorskip("torch")
    module = _load_module(TRAIN_SCRIPT, "phase4_train_focal_tversky")

    target = torch.ones(1, 8, 8, dtype=torch.long)
    target[0, 2:6, 2:6] = 2
    full = torch.ones(1)

    def logits_for(pred: object) -> object:
        return torch.nn.functional.one_hot(pred, 3).permute(0, 3, 1, 2).float() * 20.0

    missed = target.clone()
    missed[0, 2:4, 2:6] = 1  # 8 lesion pixels predicted as leaf
    extra = target.clone()
    extra[0, 0, 0:8] = 2  # 8 leaf pixels predicted as lesion
    perfect = module.focal_tversky_loss(logits_for(target), target, full)
    loss_missed = module.focal_tversky_loss(logits_for(missed), target, full)
    loss_extra = module.focal_tversky_loss(logits_for(extra), target, full)
    assert float(perfect) < float(loss_extra) < float(loss_missed)
    partial = torch.zeros(1)
    assert torch.isclose(
        module.focal_tversky_loss(logits_for(target), target, partial),
        module.nd02_loss(logits_for(target), target, partial),
    )


def test_area_loss_options_are_registered() -> None:
    """nd02_area / nd02_area_ce2 are valid --loss values and map to their functions."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_area_opts")
    assert {"nd02_area", "nd02_area_ce2"} <= set(module.LOSS_CHOICES)
    assert module.train_loss_fn("nd02_area") is module.nd02_area_loss
    assert module.train_loss_fn("nd02_area_ce2") is module.nd02_area_ce2_loss
    assert module.AREA_CE2_WEIGHTS == (1.0, 1.0, 2.0)
    args = module.build_parser().parse_args(["--loss", "nd02_area_ce2"])
    assert args.loss == "nd02_area_ce2"


def test_manifest_class_weights_follow_the_loss() -> None:
    """The exported manifest records the CE weights the loss really used (C3: 1, 1, 2)."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_manifest_weights")
    assert module.loss_class_weights("nd02_area_ce2") == (1.0, 1.0, 2.0)
    for loss in ("nd02", "nd02_area"):
        assert module.loss_class_weights(loss) == module.CLASS_WEIGHTS == (1.0, 1.0, 4.0)
    src = TRAIN_SCRIPT.read_text(encoding="utf-8")
    assert '"class_weights": list(CLASS_WEIGHTS)' not in src
    assert 'loss_class_weights(str(checkpoint.get("loss")' in src


def test_area_loss_penalises_ratio_error() -> None:
    """The area term is zero for a perfect map and grows with the lesion-ratio error."""
    torch = pytest.importorskip("torch")
    module = _load_module(TRAIN_SCRIPT, "phase4_train_area_loss")

    target = torch.ones(1, 16, 16, dtype=torch.long)
    target[0, 4:8, 4:8] = 2
    full = torch.ones(1)

    def logits_for(pred: object) -> object:
        return torch.nn.functional.one_hot(pred, 3).permute(0, 3, 1, 2).float() * 20.0

    perfect = logits_for(target)
    assert torch.isclose(module.nd02_area_loss(perfect, target, full), module.nd02_loss(perfect, target, full))
    over = target.clone()
    over[0, 8:16, 0:16] = 2  # lesion ratio 0.0625 -> 0.5625
    gap = module.nd02_area_loss(logits_for(over), target, full) - module.nd02_loss(logits_for(over), target, full)
    assert float(gap) > 0.1
    partial = torch.zeros(1)
    assert torch.isclose(
        module.nd02_area_loss(logits_for(over), target, partial),
        module.nd02_loss(logits_for(over), target, partial),
    )
    logits = torch.randn(2, 3, 16, 16, requires_grad=True)
    loss = module.nd02_area_ce2_loss(logits, target.repeat(2, 1, 1), torch.ones(2))
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_gate_c_baseline_model_diff_is_zero_for_same_model() -> None:
    """The paired baseline CI is exactly zero when both models score the same."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_baseline_diff")
    dices = [0.1, 0.5, 0.7, 0.2]
    groups = ["g1", "g2", "g3", "g4"]
    diff = module.baseline_model_diff(dices, dices, groups, n_resamples=200)
    assert diff == {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    parser = module.build_parser()
    args = parser.parse_args(["gate-c", "--model", "m.onnx", "--baseline-model", "b.onnx"])
    assert args.baseline_model == "b.onnx"


def test_gate_c_baseline_block_skips_no_lesion_cases() -> None:
    """A no-lesion case (Dice None) must not reach mean/round/bootstrap in the baseline block."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_baseline_none")
    unet = [0.6, None, 0.8, 0.4]
    base = [0.5, None, 0.7, None]
    groups = ["g1", "g2", "g3", "g4"]
    diff = module.baseline_model_diff(unet, base, groups, n_resamples=200)
    assert diff["point"] == pytest.approx(0.1, abs=1e-4)
    block = module.build_baseline_block(
        "b.onnx", "0" * 64, unet, base, groups, n_resamples=200
    )
    assert block["lesion_dice_mean"] == pytest.approx(0.6, abs=1e-4)
    assert block["lesion_dice_n"] == 2
    assert block["per_case_baseline_dice"] == [0.5, None, 0.7, None]
    assert block["unet_minus_baseline_dice"] == diff
    with pytest.raises(ValueError):
        module.baseline_model_diff([None], [0.3], ["g1"], n_resamples=10)


def test_run_export_manifest_seed_comes_from_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A seed-20261128 checkpoint exported without --seed is labelled 20261128, not the default."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_export_seed")
    fake, _ = _patch_export_pipeline(module, monkeypatch, tmp_path)
    fake.checkpoint = {"model": {}, "ep": 7, "input_size": 256, "seed": 20261128}
    seen: list[int] = []
    monkeypatch.setattr(
        module, "split_train_dev", lambda s, **kw: (seen.append(kw["seed"]), ([], list(s)))[1]
    )

    manifest = module.run_export(_export_args(module, tmp_path))
    assert manifest["seed"] == 20261128
    assert seen == [20261128]
    on_disk = json.loads((tmp_path / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    assert on_disk["seed"] == 20261128


def test_checkpoint_seed_falls_back_for_old_checkpoints() -> None:
    module = _load_module(TRAIN_SCRIPT, "phase4_train_ckpt_seed")
    assert module.checkpoint_seed({"seed": 20261128}, 20261127) == 20261128
    assert module.checkpoint_seed({}, 20261127) == 20261127


def test_check_resume_compatible_rejects_changed_options() -> None:
    """--resume must refuse a last.pt trained with another size, loss, repeat or backbone."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_resume_check")
    b1 = {"arch": "unet", "encoder": module.ENCODER_NAME, "train_size": 256,
          "loss": "nd02", "real_repeat": 1}
    ckpt = {"arch": "unet", "encoder": module.ENCODER_NAME, "input_size": 256,
            "loss": "nd02", "real_repeat": 1}
    module.check_resume_compatible(ckpt, **b1)
    # Pre-option checkpoints are the v1/B1 defaults.
    module.check_resume_compatible({}, **b1)
    for key, value in (("train_size", 384), ("loss", "focal_tversky"), ("real_repeat", 3),
                       ("encoder", "tu-mobilenetv3_large_100")):
        with pytest.raises(RuntimeError, match="--resume settings differ"):
            module.check_resume_compatible(ckpt, **{**b1, key: value})
    with pytest.raises(RuntimeError, match="real_repeat"):
        module.check_resume_compatible({**ckpt, "real_repeat": 3}, **b1)


def test_eval_fixed_mean_refuses_ds17_through_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative path inside a ds17 folder must still be refused for fixed_mean."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_ds17_rel")
    inner = tmp_path / "03_ds17_val_20" / "labels"
    inner.mkdir(parents=True)
    monkeypatch.chdir(inner)
    with pytest.raises(PermissionError, match="training labels"):
        module.train_mean_lesion_ratio(Path("."))


@pytest.mark.parametrize("split", ["test", " TEST ", "Test"])
def test_eval_split_csv_rejects_test_rows_with_bom(tmp_path: Path, split: str) -> None:
    """Test rows are refused regardless of case, spaces or a UTF-8 BOM header."""
    module = _load_module(EVAL_SCRIPT, "phase4_eval_unet_gates_split_bom")
    split_csv = tmp_path / "split.csv"
    split_csv.write_text(
        f"split,class,relpath\nval,Tomato___healthy,a.jpg\n{split},Tomato___healthy,b.jpg\n",
        encoding="utf-8-sig",
    )
    pv_dir = tmp_path / "pv"
    pv_dir.mkdir()
    with pytest.raises(AssertionError, match="test split"):
        module._load_healthy_paths(split_csv, pv_dir, 5)
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    (val_dir / "mapping.csv").write_text(
        f"split,expected_mask,work_image\n{split},m.png,i.png\n", encoding="utf-8-sig"
    )
    with pytest.raises(AssertionError, match="test split"):
        module._load_val_cases(val_dir)


def test_edge_small_pixel_weights_focus_on_margins_and_tiny_lesions() -> None:
    """edge_small spatial weights must normalize to mean 1 and boost margins + tiny spots."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_edge_small")
    assert "edge_small" in module.LOSS_CHOICES
    assert module.train_loss_fn("edge_small") is module.edge_small_loss

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:56, 8:56] = 1  # healthy leaf
    mask[16:32, 16:32] = 2  # large lesion (16x16 = 256 px)
    mask[44:46, 44:46] = 2  # tiny lesion (2x2 = 4 px)

    w = module.edge_small_pixel_weights_np(mask)
    assert w.shape == (64, 64) and w.dtype == np.float32
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-5)
    # Leaf margin beats healthy interior.
    assert float(w[8, 30]) > float(w[40, 20])
    # Tiny spot beats large lesion core.
    assert float(w[44, 44]) > float(w[24, 24])


def test_d4_augment_color_strong_preserves_mask_sync_and_determinism() -> None:
    """color_strong preset keeps mask geometry in sync and is deterministic per RNG seed."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_aug_strong")
    rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    rgb[10:50, 15:45] = (60, 140, 70)
    rgb[20:30, 20:30] = (90, 70, 50)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:50, 15:45] = 1
    mask[20:30, 20:30] = 2

    img1, m1 = module.d4_augment(rgb, mask, np.random.default_rng(123), preset="color_strong")
    img2, m2 = module.d4_augment(rgb, mask, np.random.default_rng(123), preset="color_strong")
    assert img1.shape == rgb.shape and img1.dtype == np.uint8
    np.testing.assert_array_equal(img1, img2)
    np.testing.assert_array_equal(m1, m2)
    # Geometry matches default preset on the same seed.
    _, m_def = module.d4_augment(rgb, mask, np.random.default_rng(123), preset="default")
    np.testing.assert_array_equal(m1, m_def)
    assert int((m1 == 2).sum()) == int((mask == 2).sum())
    assert not np.array_equal(img1, rgb)

    with pytest.raises(ValueError, match="unknown aug preset"):
        module.d4_augment(rgb, mask, np.random.default_rng(1), preset="bogus")


def test_check_resume_compatible_rejects_aug_preset_mismatch() -> None:
    """--resume must reject a changed --aug-preset while defaulting old checkpoints to default."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_resume_aug")
    base = {
        "arch": "unet",
        "encoder": module.ENCODER_NAME,
        "train_size": 256,
        "loss": "nd02",
        "real_repeat": 1,
        "aug_preset": "default",
    }
    module.check_resume_compatible({}, **base)
    with pytest.raises(RuntimeError, match="aug_preset"):
        module.check_resume_compatible({}, **{**base, "aug_preset": "color_strong"})
    with pytest.raises(RuntimeError, match="aug_preset"):
        module.check_resume_compatible({"aug_preset": "color_strong"}, **base)
    module.check_resume_compatible({"aug_preset": "color_strong"}, **{**base, "aug_preset": "color_strong"})


def test_error_targeted_kaggle_notebook_and_parser_flags() -> None:
    """Error-targeted Kaggle notebook must stay valid JSON, leak-free, and parseable."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_err_nb")
    parser = module.build_parser()
    for extra in (
        ["--loss", "edge_small", "--aug-preset", "default", "--train-size", "256"],
        ["--loss", "nd02", "--aug-preset", "color_strong", "--train-size", "256"],
        ["--loss", "nd02", "--aug-preset", "default", "--train-size", "384"],
    ):
        args = parser.parse_args(extra)
        assert args.loss in module.LOSS_CHOICES
        assert args.aug_preset in module.AUG_PRESETS

    nb_path = REPO_ROOT / "tools" / "phase4" / "kaggle" / "error_targeted_experiments.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
    code = "\n".join(
        line.rstrip("\n")
        for c in nb["cells"]
        if c["cell_type"] == "code"
        for line in c["source"]
        if not line.lstrip().startswith("!")
    )
    ast.parse(code)
    for bad in ("leaftrace_sealed", "test_manifest_pending_seal", "03_ds17_val_20"):
        assert bad not in code.lower()


def test_train_progress_prevents_mcid_downward_dice_ratchet() -> None:
    """MCID tie-break must anchor to peak passing real Dice so best.pt cannot drift downward."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_mcid_ratchet")
    progress = module.TrainProgress(
        select_metric="real_dice",
        requested_metric="real_dice",
        real_n=5,
        patience=20,
        mcid=0.02,
    )

    # Failing healthy gate with high Dice must NOT raise the passing peak.
    progress.update(
        _rec(1, real_lesion_dice=0.90, real_ratio_mae_pp=1.0, devval_healthy_fp_rate=0.20)
    )
    assert progress.selected["epoch"] == 1

    # First passing epoch sets peak = 0.60.
    _, rep2 = progress.update(
        _rec(2, real_lesion_dice=0.600, real_ratio_mae_pp=10.0, devval_healthy_fp_rate=0.01)
    )
    assert rep2 is True
    assert progress.selected["epoch"] == 2

    # Within MCID (0.585 > 0.600 - 0.02) and lower MAE -> allowed to replace.
    _, rep3 = progress.update(
        _rec(3, real_lesion_dice=0.585, real_ratio_mae_pp=8.0, devval_healthy_fp_rate=0.01)
    )
    assert rep3 is True
    assert progress.selected["epoch"] == 3

    # Pairwise delta vs ep3 is -0.015 (within 0.02), BUT vs peak 0.600 it is -0.030 -> MUST reject.
    _, rep4 = progress.update(
        _rec(4, real_lesion_dice=0.570, real_ratio_mae_pp=6.0, devval_healthy_fp_rate=0.01)
    )
    assert rep4 is False
    assert progress.selected["epoch"] == 3

    # Peak survives checkpoint state_dict / load_checkpoint round-trip.
    restored = module.TrainProgress(
        select_metric="real_dice",
        requested_metric="real_dice",
        real_n=5,
        patience=20,
        mcid=0.02,
    )
    restored.load_checkpoint({"progress": progress.state_dict()})
    _, rep5 = restored.update(
        _rec(5, real_lesion_dice=0.575, real_ratio_mae_pp=2.0, devval_healthy_fp_rate=0.01)
    )
    assert rep5 is False
    assert restored.selected["epoch"] == 3


def test_run_train_resume_preserves_lr_scheduler_and_scaler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming from last.pt must continue CosineAnnealingLR and GradScaler without LR jump."""
    import csv
    import math
    import pickle
    from contextlib import nullcontext
    from types import SimpleNamespace

    module = _load_module(TRAIN_SCRIPT, "phase4_train_resume_sched")

    class _FakeTensor:
        def __init__(self, val: float = 0.25) -> None:
            self.val = float(val)

        def to(self, _device: object, non_blocking: bool = False) -> _FakeTensor:
            return self

        def backward(self) -> None:
            return None

        def item(self) -> float:
            return self.val

    class _FakeModel:
        def __init__(self) -> None:
            self.weight = 1.0

        def to(self, _device: object) -> _FakeModel:
            return self

        def parameters(self) -> list[float]:
            return [self.weight]

        def train(self) -> None:
            return None

        def __call__(self, _x: object) -> _FakeTensor:
            return _FakeTensor(0.25)

        def state_dict(self) -> dict[str, float]:
            return {"w": self.weight}

        def load_state_dict(self, state: dict[str, float]) -> None:
            self.weight = float(state["w"])

    class _FakeAdamW:
        def __init__(self, _params: object, lr: float, weight_decay: float = 0.0) -> None:
            self.param_groups = [{"lr": float(lr), "initial_lr": float(lr)}]
            self.weight_decay = weight_decay

        def zero_grad(self, set_to_none: bool = False) -> None:
            return None

        def step(self) -> None:
            return None

        def state_dict(self) -> dict[str, object]:
            return {"param_groups": [dict(g) for g in self.param_groups]}

        def load_state_dict(self, state: dict[str, object]) -> None:
            self.param_groups = [dict(g) for g in state["param_groups"]]

    class _FakeCosineAnnealingLR:
        def __init__(self, optimizer: _FakeAdamW, T_max: int, eta_min: float = 0.0) -> None:
            self.optimizer = optimizer
            self.T_max = int(T_max)
            self.eta_min = float(eta_min)
            self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
            self.last_epoch = 0

        def step(self) -> None:
            self.last_epoch += 1
            for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
                group["lr"] = self.eta_min + 0.5 * (base - self.eta_min) * (
                    1.0 + math.cos(math.pi * self.last_epoch / float(self.T_max))
                )

        def state_dict(self) -> dict[str, object]:
            return {
                "T_max": self.T_max,
                "eta_min": self.eta_min,
                "base_lrs": list(self.base_lrs),
                "last_epoch": self.last_epoch,
            }

        def load_state_dict(self, state: dict[str, object]) -> None:
            self.T_max = int(state["T_max"])
            self.eta_min = float(state["eta_min"])
            self.base_lrs = [float(v) for v in state["base_lrs"]]
            self.last_epoch = int(state["last_epoch"])

    scaler_restored: list[float] = []

    class _FakeGradScaler:
        def __init__(self, _dev: str, enabled: bool = False) -> None:
            self.enabled = enabled
            self.scale_val = 65536.0

        def scale(self, loss: _FakeTensor) -> _FakeTensor:
            return loss

        def step(self, optimizer: _FakeAdamW) -> None:
            optimizer.step()

        def update(self) -> None:
            self.scale_val *= 0.5

        def state_dict(self) -> dict[str, float]:
            return {"scale": self.scale_val}

        def load_state_dict(self, state: dict[str, float]) -> None:
            self.scale_val = float(state["scale"])
            scaler_restored.append(self.scale_val)

    fake_torch = SimpleNamespace(
        optim=SimpleNamespace(
            AdamW=_FakeAdamW,
            lr_scheduler=SimpleNamespace(CosineAnnealingLR=_FakeCosineAnnealingLR),
        ),
        amp=SimpleNamespace(GradScaler=_FakeGradScaler),
        autocast=lambda device_type="cpu", enabled=False: nullcontext(),
        save=lambda obj, path: Path(path).write_bytes(pickle.dumps(obj)),
        load=lambda path, map_location=None, weights_only=False: pickle.loads(
            Path(path).read_bytes()
        ),
    )

    class _FakeLoader:
        def __init__(self) -> None:
            self.dataset = SimpleNamespace(set_epoch=lambda _ep: None)

        def __iter__(self):
            yield (_FakeTensor(), _FakeTensor(), _FakeTensor())

    sample_train = module.Sample(
        key="t1",
        split="train",
        image=tmp_path / "t.png",
        mask=tmp_path / "tm.png",
        full=1,
        source_type="ds16",
    )
    sample_dev = module.Sample(
        key="d1",
        split="devval",
        image=tmp_path / "d.png",
        mask=tmp_path / "dm.png",
        full=1,
        source_type="ds16",
    )

    monkeypatch.setattr(module, "_torch", lambda: fake_torch)
    monkeypatch.setattr(module, "set_seed", lambda *_a, **_kw: None)
    monkeypatch.setattr(module, "discover_samples", lambda *_a, **_kw: [sample_train, sample_dev])
    monkeypatch.setattr(module, "split_train_dev", lambda *_a, **_kw: ([sample_train], [sample_dev]))
    monkeypatch.setattr(module, "_device", lambda: SimpleNamespace(type="cpu"))
    monkeypatch.setattr(module, "build_model", lambda **_kw: _FakeModel())
    monkeypatch.setattr(module, "_make_loader", lambda *_a, **_kw: _FakeLoader())
    monkeypatch.setattr(module, "train_loss_fn", lambda _name: (lambda *_a: _FakeTensor(0.25)))
    monkeypatch.setattr(
        module,
        "evaluate",
        lambda *_a, **_kw: module.EvalMetrics(
            loss=0.2,
            leaf_dice=0.9,
            lesion_dice=0.5,
            n=1,
            healthy_fp_rate=0.0,
            n_healthy=1,
            real_n=1,
            real_lesion_dice=0.5,
            real_ratio_mae_pp=5.0,
        ),
    )

    def _make_args(out_dir: Path, *, epochs: int, resume: bool) -> SimpleNamespace:
        return SimpleNamespace(
            data_root=str(tmp_path),
            out_dir=str(out_dir),
            exclude=(),
            dev_fraction=0.15,
            seed=42,
            epochs=epochs,
            batch_size=1,
            lr=3e-4,
            patience=20,
            num_workers=0,
            resume=resume,
            backbone="b1",
            arch=None,
            encoder=None,
            train_size=256,
            loss="nd02",
            real_repeat=1,
            aug_preset="default",
            select_metric="real_dice",
            select_mcid=0.02,
            select_max_healthy_fp=0.05,
        )

    def _read_lrs(out_dir: Path) -> list[float]:
        with (out_dir / "train_history.csv").open(encoding="utf-8") as fp:
            return [float(r["lr"]) for r in csv.DictReader(fp)]

    # 1. Continuous 4-epoch reference run.
    full_dir = tmp_path / "full"
    module.run_train(_make_args(full_dir, epochs=4, resume=False))
    expected_lrs = _read_lrs(full_dir)
    assert len(expected_lrs) == 4
    assert expected_lrs[2] < expected_lrs[1] < expected_lrs[0]

    # 2. Split 2 + 2 resumed run (total T_max=4 via early stop at epoch 2, then resume to 4).
    part_dir = tmp_path / "part"
    stop_args = _make_args(part_dir, epochs=4, resume=False)
    stop_args.patience = 1  # ep1 improves (bad=0), ep2 equal (bad=1) -> stops after ep2 with T_max=4.
    module.run_train(stop_args)
    assert len(_read_lrs(part_dir)) == 2

    ckpt = pickle.loads((part_dir / "last.pt").read_bytes())
    assert "scheduler" in ckpt
    assert "scaler" in ckpt
    assert ckpt["scheduler"]["last_epoch"] == 2

    scaler_restored.clear()
    resume_args = _make_args(part_dir, epochs=4, resume=True)
    resume_args.patience = 20
    module.run_train(resume_args)
    resumed_lrs = _read_lrs(part_dir)
    assert resumed_lrs == pytest.approx(expected_lrs, rel=1e-6, abs=1e-9)
    assert scaler_restored == [16384.0]

    # 3. Legacy last.pt without "scheduler"/"scaler" keys still advances LR instead of resetting to ep0.
    legacy_dir = tmp_path / "legacy"
    legacy_stop = _make_args(legacy_dir, epochs=4, resume=False)
    legacy_stop.patience = 1
    module.run_train(legacy_stop)
    legacy_ckpt = pickle.loads((legacy_dir / "last.pt").read_bytes())
    legacy_ckpt.pop("scheduler", None)
    legacy_ckpt.pop("scaler", None)
    (legacy_dir / "last.pt").write_bytes(pickle.dumps(legacy_ckpt))

    legacy_resume = _make_args(legacy_dir, epochs=4, resume=True)
    legacy_resume.patience = 20
    module.run_train(legacy_resume)
    assert _read_lrs(legacy_dir) == pytest.approx(expected_lrs, rel=1e-6, abs=1e-9)


def test_train_script_area_resize_copy_matches_core() -> None:
    from leaftrace.core.int_area import resize_area_int

    module = _load_module(TRAIN_SCRIPT, "phase4_train_area_copy")
    rng = np.random.default_rng(20261206)
    for h, w, oh, ow in ((300, 300, 256, 256), (517, 389, 256, 128), (64, 64, 64, 64)):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        np.testing.assert_array_equal(
            module.resize_area_int(img, ow, oh), resize_area_int(img, ow, oh)
        )


@pytest.mark.parametrize("shape", [(512, 512), (600, 400), (300, 700), (100, 100), (120, 300)])
def test_train_normalize_rgb_matches_inference_preprocess(shape: tuple[int, int]) -> None:
    """Training input equals the inference tensor for larger and smaller sources."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_normalize_match")
    rng = np.random.default_rng(sum(shape))
    img = rng.integers(0, 256, size=(*shape, 3), dtype=np.uint8)
    got = module.normalize_rgb(img, 256)
    ref = preprocess_unet_rgb(img, 256)[0]
    np.testing.assert_array_equal(got, ref)


def test_check_resume_compatible_rejects_seed_and_select_metric() -> None:
    module = _load_module(TRAIN_SCRIPT, "phase4_train_resume_seed")
    b1 = {"arch": "unet", "encoder": module.ENCODER_NAME, "train_size": 256,
          "loss": "nd02", "real_repeat": 1}
    ckpt = {"arch": "unet", "encoder": module.ENCODER_NAME, "input_size": 256,
            "loss": "nd02", "real_repeat": 1, "seed": 20261127, "select_metric": "real_dice"}
    module.check_resume_compatible(ckpt, **b1, seed=20261127, select_metric="real_dice")
    with pytest.raises(RuntimeError, match="seed"):
        module.check_resume_compatible(ckpt, **b1, seed=20261128, select_metric="real_dice")
    with pytest.raises(RuntimeError, match="select_metric"):
        module.check_resume_compatible(ckpt, **b1, seed=20261127, select_metric="val_dice")
    # Checkpoints without the keys (older runs) are still accepted.
    module.check_resume_compatible(
        {k: v for k, v in ckpt.items() if k not in ("seed", "select_metric")},
        **b1, seed=20261128, select_metric="val_dice",
    )


class _FakeCosine:
    """Recursive CosineAnnealingLR update (eta_min 0), as torch applies it per step."""

    def __init__(self, lr: float, t_max: int) -> None:
        self.optimizer = SimpleNamespace(param_groups=[{"lr": lr, "initial_lr": lr}])
        self.t_max = t_max
        self.last_epoch = 0
        self.loaded: object = None

    def step(self) -> None:
        import math

        self.last_epoch += 1
        e, t = self.last_epoch, self.t_max
        for g in self.optimizer.param_groups:
            g["lr"] = (1 + math.cos(math.pi * e / t)) / (1 + math.cos(math.pi * (e - 1) / t)) * g["lr"]

    def load_state_dict(self, state: object) -> None:
        self.loaded = state


def test_restore_schedule_state_loads_stored_states() -> None:
    module = _load_module(TRAIN_SCRIPT, "phase4_train_sched_stored")
    sched = _FakeCosine(3e-4, 60)
    scaler = SimpleNamespace(loaded=None)
    scaler.load_state_dict = lambda state: setattr(scaler, "loaded", state)
    mode = module.restore_schedule_state(
        {"scheduler": {"last_epoch": 7}, "scaler": {"scale": 1024.0}}, sched, scaler, epochs_run=7
    )
    assert mode == "stored"
    assert sched.loaded == {"last_epoch": 7} and scaler.loaded == {"scale": 1024.0}


def test_restore_schedule_state_replays_old_checkpoints() -> None:
    """Old last.pt: LR is replayed from initial_lr, not decayed twice."""
    import math

    module = _load_module(TRAIN_SCRIPT, "phase4_train_sched_replay")
    sched = _FakeCosine(3e-4, 60)
    # optimizer.load_state_dict already put the decayed LR of epoch 20 back.
    sched.optimizer.param_groups[0]["lr"] = 1.23e-4
    mode = module.restore_schedule_state({}, sched, None, epochs_run=20)
    assert mode == "replayed"
    expected = 3e-4 * (1 + math.cos(math.pi * 20 / 60)) / 2
    assert sched.optimizer.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-12)
    assert sched.last_epoch == 20


def test_run_cost_scales_by_b1_row_wherever_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Web P95 estimates divide by the b1 row even when b1 is not listed first."""
    module = _load_module(TRAIN_SCRIPT, "phase4_train_cost_b1")
    p95 = {"b1": 10.0, "unet_mnv3l": 30.0}

    class _Model:
        def __init__(self, encoder: str) -> None:
            self.encoder = encoder

        def eval(self) -> _Model:
            return self

        def parameters(self) -> list[object]:
            return []

        def __call__(self, x: object) -> object:
            return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((1, 3, 2, 2))))

    fake_torch = SimpleNamespace(
        manual_seed=lambda seed: None,
        no_grad=lambda: __import__("contextlib").nullcontext(),
        from_numpy=lambda x: x,
        __version__="fake",
    )
    monkeypatch.setattr(module, "_torch", lambda: fake_torch)
    monkeypatch.setattr(module, "build_model", lambda **kw: _Model(kw["encoder"]))
    monkeypatch.setattr(module, "count_macs", lambda model: 0)

    def fake_export(model: _Model, path: Path) -> Path:
        path.write_bytes(model.encoder.encode())
        return path

    monkeypatch.setattr(module, "export_onnx", fake_export)
    monkeypatch.setattr(
        module, "_ort_session",
        lambda path: SimpleNamespace(run=lambda names, feeds: [np.zeros((1, 3, 2, 2))]),
    )

    def fake_bench(path: Path, **kw: object) -> dict[str, float]:
        name = path.stem.removeprefix("cost_")
        return {"p50_ms": p95[name], "p95_ms": p95[name]}

    monkeypatch.setattr(module, "benchmark_onnx", fake_bench)
    args = SimpleNamespace(out_dir=str(tmp_path), cost_backbones="unet_mnv3l,b1", cost_threads="4")
    report = module.run_cost(args)
    by_name = {row["backbone"]: row for row in report["rows"]}
    assert [row["backbone"] for row in report["rows"]] == ["unet_mnv3l", "b1"]
    assert by_name["b1"]["ratio_to_b1"] == 1.0
    assert by_name["unet_mnv3l"]["ratio_to_b1"] == 3.0

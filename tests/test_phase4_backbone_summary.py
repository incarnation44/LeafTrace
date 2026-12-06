"""tools/phase4/summarize_backbone_runs.py on synthetic run folders."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from tools.phase4 import summarize_backbone_runs as sbr

SEEDS = (20261127, 20261128)


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make_run(
    root: Path,
    backbone: str,
    seed: int,
    real_dice: float | None,
    *,
    manifest_seed: int | None = None,
    healthy_ok: bool = True,
    gate_d_ok: bool = True,
    fallback: bool = False,
    p95: float = 60.0,
    with_backbone_arg: bool = True,
    model_bytes: bytes | None = None,
) -> Path:
    run_dir = root / f"{backbone}-{seed}"
    args: dict[str, Any] = {"seed": seed, "mode": "train"}
    if with_backbone_arg:
        args["backbone"] = backbone
    _write(
        run_dir / "train_report.json",
        {
            "args": args,
            "selection": {
                "metric": "val_dice" if fallback else "real_dice",
                "fallback_to_val_dice": fallback,
                "best_epoch": 10,
                "best_real_lesion_dice": real_dice,
                "best_real_ratio_mae_pp": 8.0,
                "best_devval_lesion_dice": 0.83,
                "devval_healthy_fp_rate": 0.0 if healthy_ok else 0.2,
                "healthy_gate_passed": healthy_ok,
            },
        },
    )
    sha = hashlib.sha256(model_bytes or b"model").hexdigest()
    _write(
        run_dir / "MODEL_MANIFEST.json",
        {
            "model": "leaftrace_unet.onnx",
            "sha256": sha,
            "seed": manifest_seed if manifest_seed is not None else seed,
            "bench_fp32": {"p95_ms": p95},
        },
    )
    _write(run_dir / "gate_d_report.json", {"passed": gate_d_ok})
    return run_dir


def make_eight(root: Path) -> None:
    dice = {
        "unet_mnv3l": (0.55, 0.57),
        "fpn_effb0": (0.52, 0.50),
        "unetpp_mnv3s": (0.58, 0.54),
        "segformer_b0": (0.49, 0.51),
    }
    for backbone, values in dice.items():
        for seed, value in zip(SEEDS, values, strict=True):
            make_run(root, backbone, seed, value)


def test_mean_std_and_candidate(tmp_path: Path) -> None:
    make_eight(tmp_path)
    runs = sbr.collect_runs(tmp_path)
    assert len(runs) == 8
    rows = {r["backbone"]: r for r in sbr.summarize_backbones(runs)}
    assert rows["unet_mnv3l"]["real_dice_mean"] == pytest.approx(0.56)
    assert rows["unet_mnv3l"]["real_dice_std"] == pytest.approx(0.0141, abs=1e-4)
    assert rows["unetpp_mnv3s"]["real_dice_mean"] == pytest.approx(0.56)
    assert rows["unetpp_mnv3s"]["real_dice_std"] == pytest.approx(0.0283, abs=1e-4)
    assert all(r["eligible"] for r in rows.values())
    # Equal means: the lower seed spread wins.
    cand = sbr.pick_candidate(list(rows.values()))
    assert cand is not None and cand["backbone"] == "unet_mnv3l"


def test_seed_comes_from_train_report(tmp_path: Path) -> None:
    make_run(tmp_path, "fpn_effb0", 20261128, 0.5, manifest_seed=20261127)
    (run,) = sbr.collect_runs(tmp_path)
    assert run.seed == 20261128
    assert any("MODEL_MANIFEST seed 20261127" in w for w in run.warnings)


def test_backbone_falls_back_to_run_name(tmp_path: Path) -> None:
    make_run(tmp_path, "segformer_b0", 20261127, 0.5, with_backbone_arg=False)
    (run,) = sbr.collect_runs(tmp_path)
    assert run.backbone == "segformer_b0"


@pytest.mark.parametrize(
    "kwargs, problem",
    [
        ({"healthy_ok": False}, "healthy gate"),
        ({"gate_d_ok": False}, "Gate D"),
        ({"fallback": True}, "no devval real Dice"),
        ({"real_dice": None}, "no devval real Dice"),
    ],
)
def test_failed_run_makes_backbone_ineligible(
    tmp_path: Path, kwargs: dict[str, Any], problem: str
) -> None:
    make_eight(tmp_path)
    # Replace the best backbone's second seed with a broken run.
    params = {"real_dice": 0.70, **kwargs}
    make_run(tmp_path, "unetpp_mnv3s", 20261128, **params)
    rows = {
        r["backbone"]: r for r in sbr.summarize_backbones(sbr.collect_runs(tmp_path))
    }
    assert not rows["unetpp_mnv3s"]["eligible"]
    assert any(problem in p for p in rows["unetpp_mnv3s"]["problems"])
    cand = sbr.pick_candidate(list(rows.values()))
    assert cand is not None and cand["backbone"] == "unet_mnv3l"


def test_missing_seed_is_reported(tmp_path: Path) -> None:
    make_run(tmp_path, "unet_mnv3l", 20261127, 0.9)
    make_run(tmp_path, "fpn_effb0", 20261127, 0.5)
    make_run(tmp_path, "fpn_effb0", 20261128, 0.5)
    rows = {
        r["backbone"]: r for r in sbr.summarize_backbones(sbr.collect_runs(tmp_path))
    }
    assert "missing seeds [20261128]" in rows["unet_mnv3l"]["problems"]
    assert rows["segformer_b0"]["n_runs"] == 0 and not rows["segformer_b0"]["eligible"]
    cand = sbr.pick_candidate(list(rows.values()))
    assert cand is not None and cand["backbone"] == "fpn_effb0"


def test_no_eligible_candidate(tmp_path: Path) -> None:
    make_run(tmp_path, "unet_mnv3l", 20261127, 0.9, gate_d_ok=False)
    rows = sbr.summarize_backbones(sbr.collect_runs(tmp_path))
    assert sbr.pick_candidate(rows) is None


def test_model_sha_mismatch_warns(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path, "fpn_effb0", 20261127, 0.5, model_bytes=b"expected")
    (run_dir / "leaftrace_unet.onnx").write_bytes(b"other")
    (run,) = sbr.collect_runs(tmp_path)
    assert any("does not match" in w for w in run.warnings)


def test_gate_c_commands_best_seed_first(tmp_path: Path) -> None:
    make_eight(tmp_path)
    runs = sbr.collect_runs(tmp_path)
    cmds = sbr.gate_c_commands(
        runs, "unet_mnv3l", b1_model="b1 model.onnx", out_dir="out/"
    )
    assert [c["run"] for c in cmds] == ["unet_mnv3l-20261128", "unet_mnv3l-20261127"]
    argv = shlex.split(cmds[0]["command"])
    assert argv[:5] == ["uv", "run", "python", sbr.EVAL_SCRIPT, "gate-c"]
    assert argv[argv.index("--baseline-model") + 1] == "b1 model.onnx"
    assert argv[argv.index("--out-json") + 1] == "out/gate_c_unet_mnv3l-20261128.json"
    # The command must parse with the real Gate C CLI.
    from tools.phase4.eval_unet_gates import build_parser

    parsed = build_parser().parse_args(argv[4:])
    assert parsed.baseline_model == "b1 model.onnx"


def test_summarize_cli_writes_reports(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    make_eight(runs_dir)
    out_json, out_md = tmp_path / "s.json", tmp_path / "s.md"
    rc = sbr.main(
        [
            "summarize",
            "--runs-dir",
            str(runs_dir),
            "--b1-model",
            "b1.onnx",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["candidate"]["backbone"] == "unet_mnv3l"
    assert len(report["gate_c_commands"]) == 2
    md = out_md.read_text(encoding="utf-8")
    assert "0.56 ± 0.0141" in md and "**unet_mnv3l**" in md


def test_sealed_runs_dir_is_refused(tmp_path: Path) -> None:
    sealed = tmp_path / "LeafTrace_sealed"
    sealed.mkdir()
    with pytest.raises(PermissionError):
        sbr.collect_runs(sealed)


def _gate_c_report(
    unet_dice: list[float | None], base_dice: list[float | None], diff: dict[str, float]
) -> dict[str, Any]:
    return {
        "model": {"file": "leaftrace_unet.onnx", "sha256": "a" * 64},
        "unet": {
            "lesion_dice": {"point": 0.6, "ci_lo": 0.5, "ci_hi": 0.7},
            "ratio_mae_pp": {"point": 4.0, "ci_lo": 3.0, "ci_hi": 5.0},
            "healthy_fp": {"fp_rate": {"point": 0.01, "ci_lo": 0.0, "ci_hi": 0.04}},
            "per_case": [
                {"key": f"case{i}", "status": "ok", "lesion_dice_auto_leaf": d}
                for i, d in enumerate(unet_dice)
            ],
        },
        "baseline_model": {
            "file": "b1.onnx",
            "sha256": "f" * 64,
            "lesion_dice_mean": 0.48,
            "unet_minus_baseline_dice": diff,
            "per_case_baseline_dice": base_dice,
        },
        "verdict": {"passed": True},
    }


def test_compare_skips_no_lesion_cases() -> None:
    report = _gate_c_report(
        [0.6, None, 0.8, 0.5],
        [0.4, None, None, 0.5],
        {"point": 0.1, "ci_lo": 0.03, "ci_hi": 0.2},
    )
    row = sbr.compare_gate_c(report)
    assert row["paired_n"] == 2
    assert row["paired_candidate_mean"] == pytest.approx(0.55)
    assert row["paired_baseline_mean"] == pytest.approx(0.45)
    assert row["baseline_dice_n"] == 2
    assert row["verdict"] == "candidate better (CI above MCID)"


@pytest.mark.parametrize(
    "diff, verdict",
    [
        (
            {"point": 0.02, "ci_lo": 0.01, "ci_hi": 0.03},
            "candidate better, gain below MCID",
        ),
        ({"point": 0.01, "ci_lo": -0.01, "ci_hi": 0.03}, "no clear difference"),
        ({"point": -0.05, "ci_lo": -0.08, "ci_hi": -0.01}, "candidate worse"),
    ],
)
def test_compare_verdicts(diff: dict[str, float], verdict: str) -> None:
    row = sbr.compare_gate_c(_gate_c_report([0.5], [0.4], diff))
    assert row["verdict"] == verdict


def test_compare_requires_baseline_block() -> None:
    report = _gate_c_report([0.5], [0.4], {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
    del report["baseline_model"]
    with pytest.raises(ValueError, match="baseline-model"):
        sbr.compare_gate_c(report)


def test_compare_cli(tmp_path: Path) -> None:
    path = tmp_path / "gate_c_x.json"
    _write(
        path,
        _gate_c_report(
            [0.5, None], [0.4, 0.3], {"point": 0.1, "ci_lo": -0.1, "ci_hi": 0.2}
        ),
    )
    out_md = tmp_path / "cmp.md"
    assert sbr.main(["compare", "--gate-c", str(path), "--out-md", str(out_md)]) == 0
    text = out_md.read_text(encoding="utf-8")
    assert "| gate_c_x |" in text and "no clear difference" in text


def test_backbone_from_colab_run_name() -> None:
    assert sbr._backbone_from_run_name("bb_unet_mnv3l_s20261127") == "unet_mnv3l"
    assert sbr._backbone_from_run_name("fpn_effb0-20261128") == "fpn_effb0"
    assert sbr._backbone_from_run_name("odd_name") == "odd_name"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_opt_float_drops_non_finite(value: float) -> None:
    assert sbr._opt_float(value) is None


def test_compare_keeps_failed_cases_in_denominator() -> None:
    report = _gate_c_report(
        [0.6, 0.8, None],
        [0.4, 0.6, None],
        {"point": 0.1, "ci_lo": 0.03, "ci_hi": 0.2},
    )
    report["unet"]["per_case"][1]["status"] = "error"
    row = sbr.compare_gate_c(report)
    assert row["paired_n"] == 2
    assert row["paired_candidate_mean"] == pytest.approx(0.3)
    assert row["paired_baseline_mean"] == pytest.approx(0.5)


def test_compare_uses_reported_n_without_per_case_baseline() -> None:
    report = _gate_c_report([0.5], [0.4], {"point": 0.1, "ci_lo": 0.0, "ci_hi": 0.2})
    del report["baseline_model"]["per_case_baseline_dice"]
    report["baseline_model"]["lesion_dice_n"] = 17
    report["unet"]["healthy_fp"] = None
    row = sbr.compare_gate_c(report)
    assert row["baseline_dice_n"] == 17


def test_duplicate_seed_arguments_are_counted_once(tmp_path: Path) -> None:
    for seed in SEEDS:
        make_run(tmp_path, "unet_mnv3l", seed, 0.55)
    runs = sbr.collect_runs(tmp_path)
    rows = sbr.summarize_backbones(
        runs, backbones=["unet_mnv3l"], seeds=[SEEDS[0], SEEDS[1], SEEDS[0]]
    )
    assert rows[0]["n_runs"] == 2
    assert not any("missing" in p for p in rows[0]["problems"])


def test_collect_runs_skips_plain_files(tmp_path: Path) -> None:
    make_run(tmp_path, "unet_mnv3l", SEEDS[0], 0.55)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert len(sbr.collect_runs(tmp_path)) == 1


def test_summarize_cli_creates_output_folders(tmp_path: Path) -> None:
    make_eight(tmp_path / "runs")
    out_json = tmp_path / "a" / "b" / "summary.json"
    out_md = tmp_path / "c" / "d" / "summary.md"
    sbr.main(
        [
            "summarize",
            "--runs-dir", str(tmp_path / "runs"),
            "--b1-model", "b1.onnx",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ]
    )
    assert out_json.is_file() and out_md.is_file()


def test_summarize_cli_refuses_sealed_output(tmp_path: Path) -> None:
    make_eight(tmp_path / "runs")
    with pytest.raises(PermissionError):
        sbr.main(
            [
                "summarize",
                "--runs-dir", str(tmp_path / "runs"),
                "--b1-model", "b1.onnx",
                "--out-json", str(tmp_path / "LeafTrace_sealed" / "s.json"),
                "--out-md", str(tmp_path / "s.md"),
            ]
        )

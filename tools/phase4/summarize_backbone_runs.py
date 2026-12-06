"""Collect the Colab backbone runs and pick one candidate for the Gate C check vs B1.

Modes
-----
``summarize``
    Read every ``<runs-dir>/<run>/train_report.json`` (plus ``MODEL_MANIFEST.json``
    and ``gate_d_report.json`` when present), group the runs by backbone and write a
    per-backbone table of the devval real lesion Dice over the seeds (mean and
    sample standard deviation). The backbone with the highest mean real Dice whose
    runs all pass the devval healthy gate and Gate D is the candidate, and the
    ``eval_unet_gates.py gate-c --baseline-model`` commands for its runs are written
    next to the table.

``compare``
    Read the Gate C JSON reports produced by those commands and write the
    candidate-vs-B1 table (lesion Dice, paired Dice difference CI, MAE, healthy FP).

The seed of a run is taken from ``train_report.json`` (``args.seed``), never from
``MODEL_MANIFEST.json``: exports made without ``--seed`` recorded the default seed
there. A mismatch is reported as a warning.

This tool only reads training reports and Gate C JSONs. It never opens sealed test
data; every input path is checked with ``assert_safe_path``.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from leaftrace.evalkit.metrics import defined_lesion_dice, paired_defined_lesion_dice
from leaftrace.hashing import sha256_file
from leaftrace.paths import assert_safe_path

DEFAULT_BACKBONES = ("unet_mnv3l", "fpn_effb0", "unetpp_mnv3s", "segformer_b0")
DEFAULT_SEEDS = (20261127, 20261128)
DEFAULT_MODEL_NAME = "leaftrace_unet.onnx"
EVAL_SCRIPT = "tools/phase4/eval_unet_gates.py"
DEFAULT_MCID = 0.02


@dataclass
class RunSummary:
    """Metrics of one Colab run, read from its report files."""

    run: str
    backbone: str
    seed: int
    real_dice: float | None
    real_mae_pp: float | None
    devval_dice: float | None
    devval_healthy_fp: float | None
    healthy_gate_passed: bool
    gate_d_passed: bool | None
    best_epoch: int | None
    p95_ms: float | None
    model_sha256: str | None
    model_path: Path
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "model_path"}
        out["model_path"] = str(self.model_path)
        return out


def _read_json(path: Path) -> dict[str, Any]:
    assert_safe_path(path)
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return data


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    out = float(value)
    return None if not math.isfinite(out) else out


def _backbone_from_run_name(run: str) -> str:
    head, sep, tail = run.rpartition("-")
    if sep and tail.isdigit():
        return head
    head, sep, tail = run.rpartition("_s")
    if sep and tail.isdigit():
        return head.removeprefix("bb_")
    return run


def load_run(run_dir: Path, *, models_root: Path | None = None) -> RunSummary:
    """Read one run directory into a :class:`RunSummary`."""
    assert_safe_path(run_dir)
    if models_root is not None:
        assert_safe_path(models_root)
    run = run_dir.name
    report = _read_json(run_dir / "train_report.json")
    args = report.get("args") or {}
    if args.get("seed") is None:
        raise ValueError(f"{run_dir}: train_report.json has no args.seed")
    seed = int(args["seed"])
    backbone = str(args.get("backbone") or _backbone_from_run_name(run))
    sel = report.get("selection") or {}
    warnings: list[str] = []

    real_dice = _opt_float(sel.get("best_real_lesion_dice"))
    if sel.get("fallback_to_val_dice") or sel.get("metric") != "real_dice":
        warnings.append(
            "selection fell back to devval Dice; real Dice is not comparable"
        )
        real_dice = None
    if real_dice is None:
        warnings.append("no devval real lesion Dice in train_report.json")

    manifest_path = run_dir / "MODEL_MANIFEST.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    if not manifest:
        warnings.append("MODEL_MANIFEST.json missing")
    elif manifest.get("seed") is not None and int(manifest["seed"]) != seed:
        warnings.append(
            f"MODEL_MANIFEST seed {manifest['seed']} != train_report seed {seed} (report wins)"
        )

    gate_d_passed: bool | None = None
    gate_d_path = run_dir / "gate_d_report.json"
    if gate_d_path.is_file():
        gate_d_passed = bool(_read_json(gate_d_path).get("passed"))
    elif isinstance(manifest.get("gate_d"), dict):
        gate_d_passed = bool(manifest["gate_d"].get("passed"))
    else:
        warnings.append("no Gate D result")

    bench = (
        manifest.get("bench_fp32")
        if isinstance(manifest.get("bench_fp32"), dict)
        else {}
    )
    model_name = str(manifest.get("model") or DEFAULT_MODEL_NAME)
    model_path = (models_root / run if models_root else run_dir) / model_name
    assert_safe_path(model_path)
    model_sha = manifest.get("sha256")
    if model_path.is_file() and model_sha and sha256_file(model_path) != model_sha:
        warnings.append(f"{model_path} sha256 does not match MODEL_MANIFEST")

    epoch = sel.get("best_epoch")
    return RunSummary(
        run=run,
        backbone=backbone,
        seed=seed,
        real_dice=real_dice,
        real_mae_pp=_opt_float(sel.get("best_real_ratio_mae_pp")),
        devval_dice=_opt_float(sel.get("best_devval_lesion_dice")),
        devval_healthy_fp=_opt_float(sel.get("devval_healthy_fp_rate")),
        healthy_gate_passed=bool(sel.get("healthy_gate_passed")),
        gate_d_passed=gate_d_passed,
        best_epoch=int(epoch) if epoch is not None else None,
        p95_ms=_opt_float(bench.get("p95_ms")),
        model_sha256=str(model_sha) if model_sha else None,
        model_path=model_path,
        warnings=warnings,
    )


def collect_runs(
    runs_dir: Path, *, models_root: Path | None = None
) -> list[RunSummary]:
    """Load every subdirectory of ``runs_dir`` that has a ``train_report.json``."""
    assert_safe_path(runs_dir)
    if models_root is not None:
        assert_safe_path(models_root)
    run_dirs = sorted(
        p for p in runs_dir.iterdir() if p.is_dir() and (p / "train_report.json").is_file()
    )
    return [load_run(p, models_root=models_root) for p in run_dirs]


def _mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    return mean, std


def _r(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def summarize_backbones(
    runs: Sequence[RunSummary],
    *,
    backbones: Sequence[str] = DEFAULT_BACKBONES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> list[dict[str, Any]]:
    """Per-backbone mean / sample std over the expected seeds, with eligibility notes."""
    expected_seeds = list(dict.fromkeys(seeds))
    rows: list[dict[str, Any]] = []
    order = list(backbones) + sorted({r.backbone for r in runs} - set(backbones))
    for name in order:
        mine = [r for r in runs if r.backbone == name]
        by_seed: dict[int, RunSummary] = {}
        problems: list[str] = []
        for r in mine:
            if r.seed in by_seed:
                problems.append(
                    f"duplicate seed {r.seed} ({by_seed[r.seed].run}, {r.run})"
                )
            by_seed[r.seed] = r
        missing = [s for s in expected_seeds if s not in by_seed]
        if missing:
            problems.append(f"missing seeds {missing}")
        extra = sorted(set(by_seed) - set(expected_seeds))
        if extra:
            problems.append(f"unexpected seeds {extra}")
        used = [by_seed[s] for s in expected_seeds if s in by_seed]
        real = [r.real_dice for r in used if r.real_dice is not None]
        if len(real) != len(used):
            problems.append("a run has no devval real Dice")
        if not all(r.healthy_gate_passed for r in used):
            problems.append("devval healthy gate failed")
        if not all(r.gate_d_passed for r in used):
            problems.append("Gate D failed or missing")
        real_mean, real_std = _mean_std(real)
        mae_mean, mae_std = _mean_std(
            [r.real_mae_pp for r in used if r.real_mae_pp is not None]
        )
        dev_mean, dev_std = _mean_std(
            [r.devval_dice for r in used if r.devval_dice is not None]
        )
        p95 = [r.p95_ms for r in used if r.p95_ms is not None]
        fps = [r.devval_healthy_fp for r in used if r.devval_healthy_fp is not None]
        rows.append(
            {
                "backbone": name,
                "n_runs": len(used),
                "runs": [r.run for r in used],
                "real_dice_mean": _r(real_mean),
                "real_dice_std": _r(real_std),
                "real_mae_pp_mean": _r(mae_mean),
                "real_mae_pp_std": _r(mae_std),
                "devval_dice_mean": _r(dev_mean),
                "devval_dice_std": _r(dev_std),
                "devval_healthy_fp_max": _r(max(fps)) if fps else None,
                "p95_ms_max": _r(max(p95), 1) if p95 else None,
                "eligible": not problems and real_mean is not None,
                "problems": problems,
            }
        )
    return rows


def pick_candidate(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Highest mean real Dice among eligible backbones; ties: lower std, then lower P95."""
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        return None

    def key(r: dict[str, Any]) -> tuple[float, float, float]:
        std = r["real_dice_std"] if r["real_dice_std"] is not None else math.inf
        p95 = r["p95_ms_max"] if r["p95_ms_max"] is not None else math.inf
        return (-float(r["real_dice_mean"]), float(std), float(p95))

    return min(eligible, key=key)


def gate_c_commands(
    runs: Sequence[RunSummary],
    candidate: str,
    *,
    b1_model: str,
    out_dir: str,
    python: str = "uv run python",
) -> list[dict[str, str]]:
    """``gate-c --baseline-model`` command for each run of the candidate backbone.

    Runs are ordered by devval real Dice (best first). Gate C reads the DS-17 val 20
    images; it is the final check, so run it once per model and do not tune on it.
    """
    mine = sorted(
        (r for r in runs if r.backbone == candidate),
        key=lambda r: -(r.real_dice if r.real_dice is not None else -math.inf),
    )
    out: list[dict[str, str]] = []
    for r in mine:
        out_json = f"{out_dir.rstrip('/\\')}/gate_c_{r.run}.json"
        argv = [
            *shlex.split(python),
            EVAL_SCRIPT,
            "gate-c",
            "--model",
            str(r.model_path),
            "--baseline-model",
            b1_model,
            "--out-json",
            out_json,
        ]
        out.append({"run": r.run, "out_json": out_json, "command": shlex.join(argv)})
    return out


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _pm(mean: Any, std: Any) -> str:
    if mean is None:
        return "-"
    return f"{mean} ± {std}" if std is not None else f"{mean}"


def render_summary_md(report: dict[str, Any]) -> str:
    lines = [
        "# Backbone runs: devval summary",
        "",
        f"- generated: {report['generated_utc']}",
        f"- runs dir: `{report['runs_dir']}`",
        f"- seeds: {', '.join(str(s) for s in report['seeds'])} (seed read from train_report.json)",
        "- std is the sample standard deviation over seeds",
        "",
        (
            "| backbone | runs | devval real Dice | real MAE pp | devval Dice | healthy FP max "
            "| P95 ms max | eligible | notes |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["backbones"]:
        lines.append(
            "| {b} | {n} | {rd} | {mae} | {dv} | {fp} | {p95} | {el} | {notes} |".format(
                b=row["backbone"],
                n=row["n_runs"],
                rd=_pm(row["real_dice_mean"], row["real_dice_std"]),
                mae=_pm(row["real_mae_pp_mean"], row["real_mae_pp_std"]),
                dv=_pm(row["devval_dice_mean"], row["devval_dice_std"]),
                fp=_fmt(row["devval_healthy_fp_max"]),
                p95=_fmt(row["p95_ms_max"]),
                el=_fmt(row["eligible"]),
                notes="; ".join(row["problems"]) or "",
            )
        )
    lines += [
        "",
        "## Runs",
        "",
        (
            "| run | backbone | seed | real Dice | real MAE pp | devval Dice | best epoch "
            "| Gate D | model sha256 |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["runs"]:
        sha = r["model_sha256"][:16] if r["model_sha256"] else "-"
        lines.append(
            f"| {r['run']} | {r['backbone']} | {r['seed']} | {_fmt(r['real_dice'])} "
            f"| {_fmt(r['real_mae_pp'])} | {_fmt(r['devval_dice'])} | {_fmt(r['best_epoch'])} "
            f"| {_fmt(r['gate_d_passed'])} | `{sha}` |"
        )
    warn = [(r["run"], w) for r in report["runs"] for w in r["warnings"]]
    if warn:
        lines += ["", "## Warnings", ""] + [f"- {run}: {w}" for run, w in warn]
    lines += ["", "## Candidate", ""]
    cand = report["candidate"]
    if cand is None:
        lines.append("- no eligible backbone; fix the problems above before Gate C")
    else:
        lines.append(
            f"- **{cand['backbone']}**: devval real Dice "
            f"{_pm(cand['real_dice_mean'], cand['real_dice_std'])} over {cand['n_runs']} seeds"
        )
        lines += ["", "Gate C vs B1 (DS-17 val, final check only):", "", "```"]
        lines += [c["command"] for c in report["gate_c_commands"]]
        lines += ["```"]
    return "\n".join(lines) + "\n"


def run_summarize(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    models_root = Path(args.models_root) if args.models_root else None
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    assert_safe_path(args.b1_model)
    assert_safe_path(args.gate_c_out_dir)
    assert_safe_path(out_json)
    assert_safe_path(out_md)
    runs = collect_runs(runs_dir, models_root=models_root)
    if not runs:
        print(f"no train_report.json under {runs_dir}", file=sys.stderr)
        return 2
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    seeds = list(dict.fromkeys(int(s) for s in args.seeds.split(",") if s.strip()))
    rows = summarize_backbones(runs, backbones=backbones, seeds=seeds)
    cand = pick_candidate(rows)
    commands = (
        gate_c_commands(
            runs, cand["backbone"], b1_model=args.b1_model, out_dir=args.gate_c_out_dir
        )
        if cand
        else []
    )
    report = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "runs_dir": str(runs_dir),
        "seeds": seeds,
        "backbones": rows,
        "runs": [r.to_json() for r in runs],
        "candidate": cand,
        "gate_c_commands": commands,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = render_summary_md(report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0 if cand else 1


def compare_gate_c(
    report: dict[str, Any], *, mcid: float = DEFAULT_MCID
) -> dict[str, Any]:
    """Candidate-vs-baseline row from one Gate C JSON that used ``--baseline-model``."""
    base = report.get("baseline_model") or {}
    if "unet_minus_baseline_dice" not in base:
        raise ValueError(
            "Gate C report has no baseline_model block (run with --baseline-model)"
        )
    unet = report["unet"]
    keys = [str(c.get("key")) for c in unet.get("per_case", [])]
    cand_dice: list[float | None] = []
    for c in unet.get("per_case", []):
        dice = _opt_float(c.get("lesion_dice_auto_leaf"))
        # Failure-in-denominator: diseased failures keep 0.0 (matching eval_unet_gates.py);
        # only ground truths without lesion pixels are None and skipped.
        if c.get("status", "ok") != "ok" and dice is not None:
            dice = 0.0
        cand_dice.append(dice)
    base_dice = [_opt_float(v) for v in base.get("per_case_baseline_dice", [])]
    n_pairs: int | None = None
    pair_means: tuple[float | None, float | None] = (None, None)
    if keys and len(base_dice) == len(keys):
        a_vals, b_vals, _ = paired_defined_lesion_dice(cand_dice, base_dice, keys)
        n_pairs = len(a_vals)
        if a_vals:
            pair_means = (statistics.fmean(a_vals), statistics.fmean(b_vals))
    base_defined, _ = defined_lesion_dice(base_dice, list(range(len(base_dice))))
    base_n = (
        len(base_defined)
        if "per_case_baseline_dice" in base
        else base.get("lesion_dice_n")
    )
    diff = base["unet_minus_baseline_dice"]
    if diff["ci_lo"] >= mcid:
        verdict = "candidate better (CI above MCID)"
    elif diff["ci_lo"] > 0:
        verdict = "candidate better, gain below MCID"
    elif diff["ci_hi"] < 0:
        verdict = "candidate worse"
    else:
        verdict = "no clear difference"
    fp = (unet.get("healthy_fp") or {}).get("fp_rate") or {}
    return {
        "model_file": report["model"]["file"],
        "model_sha256": report["model"]["sha256"],
        "baseline_file": base["file"],
        "baseline_sha256": base["sha256"],
        "candidate_dice": unet["lesion_dice"],
        "baseline_dice_mean": base.get("lesion_dice_mean"),
        "baseline_dice_n": base_n,
        "paired_n": n_pairs,
        "paired_candidate_mean": _r(pair_means[0]),
        "paired_baseline_mean": _r(pair_means[1]),
        "diff": diff,
        "candidate_mae_pp": unet["ratio_mae_pp"],
        "candidate_healthy_fp": fp.get("point"),
        "gate_c_passed": report.get("verdict", {}).get("passed"),
        "verdict": verdict,
    }


def render_compare_md(rows: Sequence[tuple[str, dict[str, Any]]], mcid: float) -> str:
    lines = [
        "# Candidate vs B1 (Gate C, DS-17 val)",
        "",
        f"- generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- MCID for lesion Dice: {mcid}",
        (
            "- Dice diff is the paired cluster-bootstrap 95% CI from eval_unet_gates.py; "
            "no-lesion cases (Dice undefined) are skipped"
        ),
        "",
        (
            "| report | candidate sha256 | candidate Dice [CI] | B1 Dice (n) | pairs | "
            "diff [CI] | MAE pp | healthy FP | Gate C | verdict |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, row in rows:
        cd, df = row["candidate_dice"], row["diff"]
        lines.append(
            f"| {name} | `{row['model_sha256'][:16]}` "
            f"| {cd['point']} [{cd['ci_lo']}, {cd['ci_hi']}] "
            f"| {_fmt(row['baseline_dice_mean'])} ({row['baseline_dice_n']}) "
            f"| {_fmt(row['paired_n'])} "
            f"| {df['point']} [{df['ci_lo']}, {df['ci_hi']}] "
            f"| {row['candidate_mae_pp']['point']} | {_fmt(row['candidate_healthy_fp'])} "
            f"| {_fmt(row['gate_c_passed'])} | {row['verdict']} |"
        )
    shas = {row["baseline_sha256"] for _, row in rows}
    if len(shas) > 1:
        lines += ["", "- warning: reports used different baseline models"]
    elif shas:
        lines += ["", f"- baseline sha256: `{next(iter(shas))}`"]
    return "\n".join(lines) + "\n"


def run_compare(args: argparse.Namespace) -> int:
    out_json = Path(args.out_json) if args.out_json else None
    out_md = Path(args.out_md) if args.out_md else None
    if out_json is not None:
        assert_safe_path(out_json)
    if out_md is not None:
        assert_safe_path(out_md)
    rows = []
    for path_text in args.gate_c:
        path = Path(path_text)
        rows.append((path.stem, compare_gate_c(_read_json(path), mcid=args.mcid)))
    md = render_compare_md(rows, args.mcid)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({name: row for name, row in rows}, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize the backbone comparison runs"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser(
        "summarize", help="devval summary per backbone and Gate C commands"
    )
    p_sum.add_argument(
        "--runs-dir", required=True, help="Folder with one subfolder per run"
    )
    p_sum.add_argument(
        "--models-root",
        default=None,
        help="Folder holding <run>/leaftrace_unet.onnx when models are kept outside runs-dir",
    )
    p_sum.add_argument("--backbones", default=",".join(DEFAULT_BACKBONES))
    p_sum.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p_sum.add_argument("--b1-model", required=True, help="B1 ONNX for --baseline-model")
    p_sum.add_argument("--gate-c-out-dir", default="gate_c_backbone")
    p_sum.add_argument("--out-json", default="backbone_summary.json")
    p_sum.add_argument("--out-md", default="backbone_summary.md")
    p_sum.set_defaults(func=run_summarize)

    p_cmp = sub.add_parser(
        "compare", help="Candidate vs B1 table from Gate C JSON reports"
    )
    p_cmp.add_argument(
        "--gate-c", nargs="+", required=True, help="gate-c JSON report(s)"
    )
    p_cmp.add_argument("--mcid", type=float, default=DEFAULT_MCID)
    p_cmp.add_argument("--out-json", default=None)
    p_cmp.add_argument("--out-md", default=None)
    p_cmp.set_defaults(func=run_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

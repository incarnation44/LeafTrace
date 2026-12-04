"""LeafTrace Phase 4 stage 2 - local A1 (checkpoint choice) / A2 (threshold sweep).

Read-only experiment. Writes only under D:/LeafTrace_work/phase4/exp_a1_a3/.
Never installs packages, never reads sealed data, DS-17 val, split=='val' or
split=='test' images.

A1: inspect best.pt (epoch 44) / last.pt (epoch 54) / leaftrace_unet.onnx /
    train_history.csv, and compare best vs last on real-photo DS-16 devval.
    torch is probed only in already-installed interpreters; if
    segmentation_models_pytorch is absent the last.pt forward pass is recorded
    as unverified instead of being guessed.
A2: sweep p_lesion >= t inside the predicted leaf mask on the 5 DS-16 devval
    real photos, and the healthy-leaf false-positive rate on two non-val/test
    samples (51 DS-18 devval healthy + 100 PlantVillage train healthy leaves).

Usage:
    uv run python D:/LeafTrace_work/phase4/exp_a1_a3/run_a1_a2.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import platform
import pickletools
import random
import socket
import subprocess
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Early dispatch: the torch probe runs in a *different* interpreter that has
# torch but not the leaftrace package, so it must be handled before the heavy
# imports below.  The function it calls only uses stdlib + numpy + torch.
# ---------------------------------------------------------------------------


def _torch_probe_cli(argv: list[str]) -> int:
    """Compare two checkpoints with torch only (no leaftrace, no smp needed)."""
    import numpy as np
    import torch

    best_path, last_path, out_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    payload: dict[str, Any] = {
        "interpreter": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "has_smp": False,
        "checkpoints": {},
        "weight_delta": None,
        "error": None,
    }
    try:
        import importlib.util

        payload["has_smp"] = bool(importlib.util.find_spec("segmentation_models_pytorch"))
    except (ImportError, ValueError):
        payload["has_smp"] = False

    try:
        loaded = {
            "best.pt": torch.load(best_path, map_location="cpu", weights_only=False),
            "last.pt": torch.load(last_path, map_location="cpu", weights_only=False),
        }
        for name, ckpt in loaded.items():
            meta = {}
            for key in ("ep", "best", "bad", "encoder", "input_size", "classes", "seed"):
                value = ckpt.get(key)
                if isinstance(value, (int, float, str)):
                    meta[key] = value
            payload["checkpoints"][name] = meta

        sd_best = loaded["best.pt"]["model"]
        sd_last = loaded["last.pt"]["model"]
        keys_match = list(sd_best.keys()) == list(sd_last.keys())
        rel_deltas: list[float] = []
        cosines: list[float] = []
        abs_means: list[float] = []
        max_abs = 0.0
        changed = 0
        for key in sd_best:
            if key not in sd_last:
                continue
            a, b = sd_best[key], sd_last[key]
            if not bool(getattr(a, "is_floating_point", lambda: False)()) or a.shape != b.shape:
                continue
            af, bf = a.float(), b.float()
            delta = (af - bf).abs()
            mean_abs = float(delta.mean())
            max_abs = max(max_abs, float(delta.max()))
            abs_means.append(mean_abs)
            if mean_abs > 0.0:
                changed += 1
            denom = float(af.abs().mean())
            rel_deltas.append(mean_abs / denom if denom > 0.0 else 0.0)
            cosines.append(
                float(
                    torch.nn.functional.cosine_similarity(
                        af.flatten(), bf.flatten(), dim=0
                    )
                )
            )
        payload["weight_delta"] = {
            "n_float_tensors": len(abs_means),
            "changed_tensors": changed,
            "mean_abs_delta": round(float(np.mean(abs_means)), 8) if abs_means else None,
            "max_abs_delta": round(max_abs, 8),
            "median_rel_delta": round(float(np.median(rel_deltas)), 8) if rel_deltas else None,
            "mean_rel_delta": round(float(np.mean(rel_deltas)), 8) if rel_deltas else None,
            "max_rel_delta": round(float(np.max(rel_deltas)), 8) if rel_deltas else None,
            "min_cosine": round(min(cosines), 8) if cosines else None,
            "mean_cosine": round(float(np.mean(cosines)), 8) if cosines else None,
            "keys_match": bool(keys_match),
        }
    except Exception as exc:  # noqa: BLE001 - probe must never crash the caller
        payload["error"] = f"{type(exc).__name__}: {exc}"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__" and "--torch-probe" in sys.argv:
    raise SystemExit(_torch_probe_cli(sys.argv[sys.argv.index("--torch-probe") + 1:]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from leaftrace.constants import MIN_LEAF_AREA_RATIO, SEED, WORK_LONG_SIDE_PX  # noqa: E402
from leaftrace.core.int_area import resize_area_int, work_size  # noqa: E402
from leaftrace.core.io import load_image_srgb  # noqa: E402
from leaftrace.evalkit import lins_ccc, wilson_ci  # noqa: E402
from leaftrace.unet import UnetOnnxRunner, preprocess_unet_rgb  # noqa: E402
from leaftrace.unet.ort_runner import softmax_logits  # noqa: E402

REPO = Path("D:/LeafTrace")
WORK_DIR = Path("D:/LeafTrace_work/phase4/exp_a1_a3")
PKG = Path("D:/LeafTrace_work/phase4/package/leaftrace-train")
ONNX_DIR = Path("D:/LeafTrace_work/phase4/kaggle_out/phase4")
ONNX_PATH = ONNX_DIR / "leaftrace_unet.onnx"
BEST_PT = ONNX_DIR / "best.pt"
LAST_PT = ONNX_DIR / "last.pt"
HISTORY_CSV = ONNX_DIR / "train_history.csv"
MODEL_MANIFEST = ONNX_DIR / "MODEL_MANIFEST.json"
MANIFEST_CSV = PKG / "manifest.csv"
SPLIT_CANDIDATES = (
    Path("D:/LeafTrace/data/split_v1_dev.csv"),
    Path("D:/LeafTrace_work/phase1/split_v1_dev.csv"),
)
PV_COLOR_DIR = Path("D:/LeafTrace/data/raw/ds01_plantvillage/color")
ONNX_INPUT_SIZE = 256

FORBIDDEN_PATH_TOKENS = (
    "leaftrace_sealed",
    "test_manifest_pending_seal",
    "04_ds17_relabel",
    "04_ds17_relabel_10_48h",
    "03_ds17_val_20",
)
HEALTHY_FP_CUTOFF_PCT = 1.0
HEALTHY_FP_TARGET = 0.05
THRESHOLDS: tuple[float | str, ...] = (
    0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, "argmax",
)
HEALTHY_SAMPLE_SEED = 20261127


def assert_safe_path(path: str | Path) -> None:
    """Reject sealed / DS-17 val / relabel paths before any read."""
    norm = str(path).replace("\\", "/").lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in norm:
            raise PermissionError(f"forbidden path: {path}")


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Binary Dice, both-empty -> 1.0, one-empty -> 0.0."""
    p, t = np.asarray(pred, dtype=bool), np.asarray(target, dtype=bool)
    ps, ts = int(p.sum()), int(t.sum())
    if ps == 0 and ts == 0:
        return 1.0
    if ps == 0 or ts == 0:
        return 0.0
    return 2.0 * float(np.count_nonzero(p & t)) / float(ps + ts)


def fit_mask_nearest(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a {0,1,2} label map."""
    if mask.shape == shape:
        return mask
    return cv2.resize(
        np.ascontiguousarray(mask.astype(np.uint8)),
        (int(shape[1]), int(shape[0])),
        interpolation=cv2.INTER_NEAREST,
    )


# ---------------------------------------------------------------------------
# A1: checkpoint / history inspection
# ---------------------------------------------------------------------------


def checkpoint_zip_meta(path: Path) -> dict[str, Any]:
    """Read checkpoint scalars from the torch zip pickle without torch."""
    out: dict[str, Any] = {"file": path.name, "size_bytes": path.stat().st_size,
                           "sha256": sha256_file(path)}
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            pkl = next(n for n in names if n.endswith("data.pkl"))
            ops = list(pickletools.genops(zf.read(pkl)))
        out["n_zip_entries"] = len(names)
        out["storage_prefix"] = names[0].split("/")[0]
        wanted = ("ep", "best", "bad", "seed", "input_size", "classes", "encoder")
        for idx, (op, arg, _pos) in enumerate(ops):
            if op.name != "BINUNICODE" or arg not in wanted or arg in out:
                continue
            for op2, arg2, _p2 in ops[idx + 1: idx + 6]:
                if op2.name in ("BININT", "BININT1", "BININT2"):
                    out[arg] = arg2
                    break
                if op2.name in ("BINUNICODE", "SHORT_BINUNICODE"):
                    out[arg] = arg2
                    break
                if op2.name == "BINFLOAT":
                    out[arg] = arg2
                    break
    except (KeyError, StopIteration, zipfile.BadZipFile, OSError) as exc:
        out["zip_error"] = f"{type(exc).__name__}: {exc}"
    return out


def load_history(path: Path) -> list[dict[str, float]]:
    """Read train_history.csv into float rows."""
    rows: list[dict[str, float]] = []
    with path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            rows.append({k: float(v) for k, v in row.items() if k is not None and v != ""})
    return rows


def history_summary(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Best/last epoch, plateau noise and a winner's-curse inflation estimate."""
    by_ep = {int(r["epoch"]): r for r in rows}
    best_ep = max(by_ep, key=lambda e: by_ep[e]["val_lesion_dice"])
    last_ep = max(by_ep)
    best_dice = by_ep[best_ep]["val_lesion_dice"]
    last_dice = by_ep[last_ep]["val_lesion_dice"]
    plateau = [r["val_lesion_dice"] for r in rows if int(r["epoch"]) >= 30]
    sigma = float(np.std(plateau, ddof=1)) if len(plateau) > 1 else 0.0
    n_epochs = len(by_ep)
    inflation = sigma * math.sqrt(2.0 * math.log(max(n_epochs, 2)))
    tied = sorted(e for e in by_ep if by_ep[e]["val_lesion_dice"] >= best_dice - 0.005)
    return {
        "n_epochs_logged": n_epochs,
        "first_epoch": min(by_ep),
        "last_epoch": last_ep,
        "best_epoch": best_ep,
        "best_val_lesion_dice": round(best_dice, 6),
        "last_val_lesion_dice": round(last_dice, 6),
        "delta_best_minus_last": round(best_dice - last_dice, 6),
        "best_val_loss": round(by_ep[best_ep]["val_loss"], 6),
        "last_val_loss": round(by_ep[last_ep]["val_loss"], 6),
        "best_train_loss": round(by_ep[best_ep]["train_loss"], 6),
        "last_train_loss": round(by_ep[last_ep]["train_loss"], 6),
        "plateau_epochs_ge_30": len(plateau),
        "plateau_val_dice_std": round(sigma, 6),
        "plateau_val_dice_mean": round(float(np.mean(plateau)), 6),
        "plateau_val_dice_min": round(float(np.min(plateau)), 6),
        "plateau_val_dice_max": round(float(np.max(plateau)), 6),
        "argmax_selection_inflation_est": round(inflation, 6),
        "epochs_within_0.005_of_best": tied,
        "epochs_within_1sigma_of_best": sorted(
            e for e in by_ep if by_ep[e]["val_lesion_dice"] >= best_dice - sigma
        ),
    }


def probe_torch_interpreters() -> list[dict[str, Any]]:
    """List local interpreters that already import torch (nothing is installed)."""
    candidates: list[str] = []
    env_pin = os.environ.get("LEAFTRACE_TORCH_PY")
    if env_pin:
        candidates.append(env_pin)
    home = Path.home()
    for pattern in ("anaconda3/python.exe", "anaconda3/envs/*/python.exe",
                    "miniconda3/python.exe", "miniconda3/envs/*/python.exe"):
        candidates.extend(sorted(glob.glob(str(home / pattern))))
    script = (
        "import importlib.util as u, json, sys\n"
        "print(json.dumps({'python': sys.version.split()[0],"
        " 'torch': bool(u.find_spec('torch')),"
        " 'smp': bool(u.find_spec('segmentation_models_pytorch')),"
        " 'numpy': bool(u.find_spec('numpy'))}))\n"
    )
    found: list[dict[str, Any]] = []
    for exe in candidates:
        if not Path(exe).is_file():
            continue
        try:
            proc = subprocess.run(
                [exe, "-c", script], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=120, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        try:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            continue
        info["executable"] = exe
        found.append(info)
    return found


def run_torch_probe(executable: str, out_json: Path) -> dict[str, Any]:
    """Ask one interpreter for checkpoint metadata + weight deltas."""
    proc = subprocess.run(
        [executable, str(Path(__file__).resolve()), "--torch-probe",
         str(BEST_PT), str(LAST_PT), str(out_json)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, check=False,
    )
    if out_json.is_file():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        payload["probe_returncode"] = proc.returncode
        if proc.returncode != 0:
            payload["probe_stderr_tail"] = proc.stderr.strip().splitlines()[-3:]
        return payload
    return {"error": f"probe produced no json (rc={proc.returncode})",
            "stderr_tail": proc.stderr.strip().splitlines()[-3:]}


def a1_block() -> dict[str, Any]:
    """Assemble all A1 evidence."""
    out: dict[str, Any] = {}
    out["checkpoints"] = {
        "best.pt": checkpoint_zip_meta(BEST_PT),
        "last.pt": checkpoint_zip_meta(LAST_PT),
    }
    rows = load_history(HISTORY_CSV)
    out["history"] = history_summary(rows)
    manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    out["onnx"] = {
        "file": ONNX_PATH.name,
        "sha256": sha256_file(ONNX_PATH),
        "size_bytes": ONNX_PATH.stat().st_size,
        "exported_from": "best.pt (Gate D parity ran on best.pt in run_export)",
        "manifest_best_devval_lesion_dice": manifest.get("best_devval_lesion_dice"),
        "manifest_seed": manifest.get("seed"),
        "manifest_gate_b_passed": (manifest.get("gate_b") or {}).get("passed"),
        "encoder": manifest.get("encoder"),
    }
    best_sha = out["checkpoints"]["best.pt"]["sha256"]
    last_sha = out["checkpoints"]["last.pt"]["sha256"]
    out["checkpoints_identical"] = best_sha == last_sha

    interpreters = probe_torch_interpreters()
    out["torch_interpreters_found"] = interpreters
    with_torch = [i for i in interpreters if i.get("torch") and i.get("numpy")]
    with_smp = [i for i in with_torch if i.get("smp")]
    out["torch_available"] = bool(with_torch)
    out["smp_available"] = bool(with_smp)

    probe_json = WORK_DIR / "_torch_probe.json"
    probe: dict[str, Any] = {"error": "no local interpreter with torch+numpy"}
    attempts: list[dict[str, Any]] = []
    for info in with_torch:
        if probe_json.is_file():
            probe_json.unlink()
        candidate = run_torch_probe(info["executable"], probe_json)
        attempts.append({
            "executable": info["executable"],
            "ok": bool(candidate.get("checkpoints")),
            "error": candidate.get("error"),
            "stderr_tail": candidate.get("probe_stderr_tail"),
        })
        if candidate.get("checkpoints"):
            probe = candidate
            break
        probe = candidate
    out["torch_probe_attempts"] = attempts
    out["torch_probe"] = probe

    known_sha = bool((probe.get("checkpoints") or {}).get("best.pt")) and bool(
        (probe.get("checkpoints") or {}).get("last.pt")
    )
    out["best_vs_last_real_unique_check"] = {
        "direct_last_pt_inference_done": bool(with_smp),
        "reason": (
            "torch+segmentation_models_pytorch present: direct comparison possible"
            if with_smp
            else "로컬 PyTorch(+segmentation_models_pytorch) 미설치로 last.pt 직접 추론 미확인 "
                 "- torch 인터프리터는 있으나 smp가 없고 설치 금지라 순전파 미실행"
        ),
        "metadata_source": "torch.load" if known_sha else "zip pickle scan (stdlib)",
    }
    return out


# ---------------------------------------------------------------------------
# A2: inference, sweep, healthy false positives
# ---------------------------------------------------------------------------


class Predictor:
    """Thin ONNX wrapper returning upsampled 3-class probabilities."""

    def __init__(self, model_path: Path, threads: int = 4) -> None:
        assert_safe_path(model_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def probs(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        src = np.asarray(rgb)
        src_h, src_w = src.shape[:2]
        tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
        work = resize_area_int(src, tw, th) if (tw, th) != (src_w, src_h) else src
        tensor = preprocess_unet_rgb(work, size=ONNX_INPUT_SIZE)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        prob = softmax_logits(logits)
        up = np.empty((3, th, tw), dtype=np.float32)
        for cls in range(3):
            up[cls] = cv2.resize(
                np.ascontiguousarray(prob[cls]), (tw, th), interpolation=cv2.INTER_LINEAR
            )
        return up, (th, tw)


def t_label(t: float | str) -> str:
    """Stable label for a threshold entry."""
    return "argmax" if t == "argmax" else f"{float(t):.2f}"


def lesion_mask(pred: np.ndarray, p2: np.ndarray, leaf: np.ndarray, t: float | str) -> np.ndarray:
    """Lesion mask for one threshold inside the predicted leaf mask."""
    if t == "argmax":
        return (pred == 2) & leaf
    return leaf & (p2 >= float(t))


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold-free pixel AUC via average-rank Mann-Whitney U."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i: j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum = float(ranks[y].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def eval_ds16(predictor: Predictor) -> dict[str, Any]:
    """Threshold sweep on the DS-16 devval real photos listed in the manifest."""
    with MANIFEST_CSV.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    cases = [r for r in rows if r.get("source_type") == "ds16" and r.get("split") == "devval"]
    if not cases:
        raise RuntimeError("no ds16 devval rows in manifest")
    per_case: list[dict[str, Any]] = []
    for row in cases:
        image_path = PKG / row["image"]
        mask_path = PKG / row["mask"]
        assert_safe_path(image_path)
        assert_safe_path(mask_path)
        loaded = load_image_srgb(image_path)
        gt = np.asarray(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE), dtype=np.uint8)
        up, (th, tw) = predictor.probs(loaded.rgb)
        gt_fit = fit_mask_nearest(gt, (th, tw))
        gt_les = gt_fit == 2
        gt_leaf = gt_fit >= 1
        pred = up.argmax(0)
        leaf = pred >= 1
        gt_leaf_px = int(gt_leaf.sum())
        gt_ratio = 100.0 * float(gt_les.sum()) / float(gt_leaf_px) if gt_leaf_px else 0.0
        case: dict[str, Any] = {
            "key": row["image"],
            "source_relpath": row.get("source_relpath", ""),
            "image_hw": [int(loaded.rgb.shape[0]), int(loaded.rgb.shape[1])],
            "eval_hw": [th, tw],
            "gt_lesion_px": int(gt_les.sum()),
            "gt_leaf_px": gt_leaf_px,
            "gt_ratio_pct": round(gt_ratio, 4),
            "leaf_dice": round(binary_dice(leaf, gt_leaf), 4),
            "p2_mean_in_gt_lesion": round(float(up[2][gt_les].mean()), 4) if int(gt_les.sum()) else None,
            "p2_mean_in_gt_healthy_leaf": round(float(up[2][gt_leaf & ~gt_les].mean()), 4)
            if int((gt_leaf & ~gt_les).sum()) else None,
            "p2_mean_in_background": round(float(up[2][gt_fit == 0].mean()), 4) if int((gt_fit == 0).sum()) else None,
            "pixel_auc": round(rank_auc(up[2][gt_leaf], gt_les[gt_leaf]), 4)
            if int(gt_leaf.sum()) else None,
            "by_t": {},
        }
        for t in THRESHOLDS:
            les = lesion_mask(pred, up[2], leaf, t)
            leaf_px = int(leaf.sum())
            inter = int(np.count_nonzero(les & gt_les))
            case["by_t"][t_label(t)] = {
                "dice": round(binary_dice(les, gt_les), 4),
                "pred_ratio_pct": round(100.0 * float(les.sum()) / max(1, leaf_px), 4),
                "pred_ratio_gt_leaf_pct": round(
                    100.0 * float(np.count_nonzero(les & gt_leaf)) / max(1, gt_leaf_px), 4
                ),
                "lesion_px": int(les.sum()),
                "missed_gt_frac": round(
                    1.0 - inter / float(gt_les.sum()), 4
                ) if int(gt_les.sum()) else None,
            }
        per_case.append(case)

    sweep: list[dict[str, Any]] = []
    for t in THRESHOLDS:
        label = t_label(t)
        dices = [c["by_t"][label]["dice"] for c in per_case]
        preds = [c["by_t"][label]["pred_ratio_pct"] for c in per_case]
        gts = [c["gt_ratio_pct"] for c in per_case]
        errs = [abs(p - g) for p, g in zip(preds, gts, strict=True)]
        missed = [c["by_t"][label]["missed_gt_frac"] for c in per_case
                  if c["by_t"][label]["missed_gt_frac"] is not None]
        sweep.append({
            "t": label,
            "dice_mean": round(float(np.mean(dices)), 4),
            "dice_min": round(float(np.min(dices)), 4),
            "dice_per_case": [round(d, 4) for d in dices],
            "mae_pp": round(float(np.mean(errs)), 4),
            "median_ae_pp": round(float(np.median(errs)), 4),
            "lins_ccc": round(float(lins_ccc(gts, preds)), 4),
            "missed_gt_frac_mean": round(float(np.mean(missed)), 4) if missed else None,
            "over_pred_cases": int(sum(1 for p, g in zip(preds, gts, strict=True) if p > g)),
            "under_pred_cases": int(sum(1 for p, g in zip(preds, gts, strict=True) if p < g)),
            "pred_ratio_mean": round(float(np.mean(preds)), 4),
            "gt_ratio_mean": round(float(np.mean(gts)), 4),
        })
    aucs = [c["pixel_auc"] for c in per_case if c["pixel_auc"] is not None]
    return {"n_cases": len(per_case), "per_case": per_case, "sweep": sweep,
            "pixel_auc_mean": round(float(np.mean(aucs)), 4) if aucs else None}


def _healthy_items() -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build the two healthy-leaf sets; record how the split CSV was resolved."""
    meta: dict[str, Any] = {}
    with MANIFEST_CSV.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    ds18 = [
        {"key": r["image"], "path": str(PKG / r["image"]), "set": "ds18_devval_healthy"}
        for r in rows
        if r.get("source_type") == "ds18_healthy" and r.get("split") == "devval" and r.get("full") == "1"
    ]
    meta["ds18_devval_healthy"] = {
        "source": str(MANIFEST_CSV),
        "filter": "source_type==ds18_healthy & split==devval & full==1",
        "n": len(ds18),
    }

    split_csv = next((p for p in SPLIT_CANDIDATES if p.is_file()), None)
    if split_csv is None:
        raise RuntimeError(f"no split csv found in {[str(p) for p in SPLIT_CANDIDATES]}")
    meta["split_csv_used"] = str(split_csv)
    meta["split_csv_missing_expected"] = [
        str(p) for p in SPLIT_CANDIDATES if not p.is_file()
    ]
    with split_csv.open(newline="", encoding="utf-8") as fp:
        split_rows = list(csv.DictReader(fp))
    if any(r.get("split") == "test" for r in split_rows):
        raise AssertionError(f"{split_csv} must never contain test rows")
    pool = sorted(
        [r for r in split_rows if r.get("split") == "train" and r.get("class") == "Tomato___healthy"],
        key=lambda r: r["relpath"],
    )
    rng = random.Random(HEALTHY_SAMPLE_SEED)
    rng.shuffle(pool)
    picked = pool[:100]
    pv = [
        {"key": r["relpath"], "path": str(PV_COLOR_DIR / r["relpath"]), "set": "pv_train_healthy"}
        for r in picked
    ]
    missing = [p for p in pv if not Path(p["path"]).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} pv healthy files missing, e.g. {missing[0]['path']}")
    if any(r.get("split") != "train" for r in picked):
        raise AssertionError("healthy sample must come from split=='train' only")
    meta["pv_train_healthy"] = {
        "source": str(split_csv),
        "filter": "split==train & class==Tomato___healthy",
        "pool_size": len(pool),
        "seed": HEALTHY_SAMPLE_SEED,
        "n": len(pv),
        "images_root": str(PV_COLOR_DIR),
    }
    return ds18 + pv, meta


def eval_healthy(predictor: Predictor, items: list[dict[str, str]]) -> dict[str, Any]:
    """Per-threshold healthy false-positive counts on non-val/test healthy leaves."""
    per_image: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in items:
        path = Path(item["path"])
        try:
            loaded = load_image_srgb(path)
            up, (th, tw) = predictor.probs(loaded.rgb)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"key": item["key"], "set": item["set"],
                           "error": f"{type(exc).__name__}: {exc}"})
            per_image.append({"key": item["key"], "set": item["set"], "failed": True,
                              "by_t": {t_label(t): None for t in THRESHOLDS}})
            continue
        pred = up.argmax(0)
        leaf = pred >= 1
        leaf_px = int(leaf.sum())
        failed = leaf_px == 0 or float(leaf_px) < MIN_LEAF_AREA_RATIO * float(th * tw)
        row: dict[str, Any] = {
            "key": item["key"], "set": item["set"], "failed": bool(failed),
            "leaf_px_frac": round(float(leaf_px) / float(th * tw), 4), "by_t": {},
        }
        for t in THRESHOLDS:
            if failed:
                row["by_t"][t_label(t)] = None
                continue
            les = lesion_mask(pred, up[2], leaf, t)
            row["by_t"][t_label(t)] = round(100.0 * float(les.sum()) / float(leaf_px), 4)
        per_image.append(row)

    def summarize(subset: list[dict[str, Any]], n_declared: int) -> dict[str, Any]:
        out: dict[str, Any] = {"n": n_declared,
                               "n_evaluated": len([r for r in subset if not r.get("failed")]),
                               "failed": len([r for r in subset if r.get("failed")]),
                               "by_t": {}}
        for t in THRESHOLDS:
            label = t_label(t)
            fp = 0
            for r in subset:
                ratio = r["by_t"].get(label)
                if r.get("failed") or ratio is None or ratio > HEALTHY_FP_CUTOFF_PCT:
                    fp += 1
            rate, lo, hi = wilson_ci(fp, n_declared) if n_declared else (0.0, 0.0, 0.0)
            out["by_t"][label] = {
                "fp_count": fp,
                "fp_rate": round(float(rate), 4),
                "wilson_lo": round(float(lo), 4),
                "wilson_hi": round(float(hi), 4),
                "pass_point": bool(rate <= HEALTHY_FP_TARGET),
                "pass_wilson_hi": bool(hi <= HEALTHY_FP_TARGET),
            }
        return out

    ds18 = [r for r in per_image if r["set"] == "ds18_devval_healthy"]
    pv = [r for r in per_image if r["set"] == "pv_train_healthy"]

    def worst(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ranked = sorted(
            [r for r in subset if not r.get("failed") and r["by_t"].get("argmax") is not None],
            key=lambda r: -float(r["by_t"]["argmax"]),
        )
        return [
            {"key": r["key"], "argmax_ratio_pct": r["by_t"]["argmax"],
             "ratio_at_0.30_pct": r["by_t"].get("0.30")}
            for r in ranked[:5]
        ]

    return {
        "per_image": per_image,
        "errors": errors,
        "ds18_devval_healthy": {**summarize(ds18, len(ds18)), "worst_cases": worst(ds18)},
        "pv_train_healthy": {**summarize(pv, len(pv)), "worst_cases": worst(pv)},
        "combined": summarize(per_image, len(per_image)),
    }


def parity_check(predictor: Predictor, items: list[dict[str, str]]) -> dict[str, Any]:
    """Prove this sweep's argmax ratio equals the shipped UnetOnnxRunner ratio."""
    runner = UnetOnnxRunner(ONNX_PATH, intra_op_num_threads=4)
    diffs: list[float] = []
    rows: list[dict[str, Any]] = []
    for item in items[:6]:
        path = Path(item["path"])
        loaded = load_image_srgb(path)
        up, _ = predictor.probs(loaded.rgb)
        pred = up.argmax(0)
        leaf = pred >= 1
        les = (pred == 2) & leaf
        mine = 100.0 * float(les.sum()) / max(1, int(leaf.sum()))
        result = runner.analyze_image(path, display_path=path.name)
        ref = result.ratio_pct if result.ratio_pct is not None else 0.0
        diffs.append(abs(mine - float(ref)))
        rows.append({"key": item["key"], "sweep_ratio_pct": round(mine, 6),
                     "runner_ratio_pct": round(float(ref), 6),
                     "runner_status": result.status})
    return {"n_checked": len(rows), "max_abs_diff": round(max(diffs), 9) if diffs else None,
            "rows": rows,
            "matches_shipped_runner": bool(diffs and max(diffs) < 1e-6)}


def a2_recommendation(sweep: list[dict[str, Any]],
                      healthy_combined: dict[str, Any]) -> dict[str, Any]:
    """Pick a t by Dice with an MCID tie rule, gated by the healthy FP target."""
    mcid = 0.02
    merged = []
    for row in sweep:
        h = healthy_combined["by_t"][row["t"]]
        merged.append({**row, "healthy_fp_rate": h["fp_rate"],
                       "healthy_wilson_hi": h["wilson_hi"],
                       "healthy_pass_point": h["pass_point"],
                       "healthy_pass_wilson_hi": h["pass_wilson_hi"]})
    strict = [m for m in merged if m["healthy_pass_wilson_hi"]]
    point = [m for m in merged if m["healthy_pass_point"]]
    argmax = next(m for m in merged if m["t"] == "argmax")

    def t_value(m: dict[str, Any]) -> float:
        return -1.0 if m["t"] == "argmax" else float(m["t"])

    def dice_best(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        return max(pool, key=lambda m: (m["dice_mean"], t_value(m))) if pool else None

    def brief(m: dict[str, Any] | None) -> dict[str, Any] | None:
        if m is None:
            return None
        return {
            "t": m["t"], "dice_mean": m["dice_mean"], "dice_min": m["dice_min"],
            "mae_pp": m["mae_pp"], "median_ae_pp": m["median_ae_pp"],
            "lins_ccc": m["lins_ccc"], "missed_gt_frac_mean": m["missed_gt_frac_mean"],
            "over_pred_cases": m["over_pred_cases"],
            "healthy_fp_rate": m["healthy_fp_rate"], "healthy_wilson_hi": m["healthy_wilson_hi"],
        }

    dice_max = dice_best(strict)
    recommended = None
    tied: list[str] = []
    if dice_max is not None:
        tied_rows = [m for m in strict if m["dice_mean"] >= dice_max["dice_mean"] - mcid]
        tied = [m["t"] for m in tied_rows]
        recommended = max(tied_rows, key=t_value)
    point_best = dice_best(point)
    return {
        "table": merged,
        "mcid": mcid,
        "dice_max_candidate": brief(dice_max),
        "recommended": None if recommended is None else {
            **brief(recommended), "tied_within_mcid": tied,
        },
        "point_best": brief(point_best),
        "argmax_reference": brief(argmax),
        "selection_rule": (
            f"건강 잎 과검률 Wilson 95% 상한 <= 5% 인 t만 후보로 두고, 병반 Dice 평균이 "
            f"최대값 대비 {mcid} 이내(동률)인 t 중 가장 높은 t를 고른다"
            "(n=5 Dice 차이는 잡음이므로 과검 억제 쪽으로 기운다)."
        ),
        "n5_caveat": (
            "병반 Dice는 DS-16 devval 5장 평균이라 표준오차가 커 순위 변동이 가능하다; "
            "t 선택은 5장 Dice가 아니라 151장 건강 표본(과검률)으로 게이트하고, "
            f"Dice 차이가 {mcid} 미만인 t는 동률로 취급했다."
        ),
        "area_bias_note": (
            "t를 바꿔도 면적비 오차는 거의 줄지 않는다(MAE 최소는 t=0.50, Dice 최대는 t=0.05). "
            "즉 이 모델의 실사진 오차는 문턱값이 아니라 병반 확률 분포 자체(고면적 장에서 과소, "
            "저면적 장에서 과대)에서 온다."
        ),
    }


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def fmt(value: Any, digits: int = 4) -> str:
    """Format numbers for markdown tables."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "pass" if value else "FAIL"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    """Render the Korean markdown report next to the JSON."""
    a1 = report["a1"]
    a2 = report["a2"]
    rec = a2["recommendation"]
    argmax_row = rec["argmax_reference"]
    hist = a1["history"]
    ckpt = a1["checkpoints"]
    lines: list[str] = []
    add = lines.append

    add("# LeafTrace Phase 4 단계 2 — A1·A2 로컬 실험 결과")
    add("")
    add(f"- 생성: {report['ts_utc']}")
    add(f"- 모델: `{a1['onnx']['file']}` (`{a1['onnx']['sha256'][:16]}`, "
        f"{a1['onnx']['size_bytes']} bytes)")
    add(f"- 평가 대상: DS-16 devval 실사진 {a2['ds16']['n_cases']}장 "
        f"(manifest source_type=='ds16' & split=='devval')")
    add(f"- 건강 표본: DS-18 devval 건강 {a2['healthy']['ds18_devval_healthy']['n']}장 + "
        f"PlantVillage train 건강 {a2['healthy']['pv_train_healthy']['n']}장 "
        f"(합계 {a2['healthy']['combined']['n']}장, val/test 미사용)")
    add(f"- 재현: `uv run python D:/LeafTrace_work/phase4/exp_a1_a3/run_a1_a2.py`")
    add(f"- 실행 seed: {report['seed']} / ONNX threads: {report['onnx_threads']}")
    add("")
    add("## 0. 안전 준수")
    add("")
    for item in report["safety"]["checks"]:
        add(f"- {item}")
    add(f"- 수정한 저장소 파일: {report['safety']['repo_files_modified']}개 "
        f"(모든 산출물은 `{WORK_DIR}` 아래)")
    add("")

    add("## 핵심 수치 요약")
    add("")
    add("| 항목 | 값 | 근거 |")
    add("| --- | --- | --- |")
    add(f"| best.pt(에폭 {hist['best_epoch']}) val Dice / last.pt(에폭 {hist['last_epoch']}) val Dice | "
        f"{hist['best_val_lesion_dice']:.4f} / {hist['last_val_lesion_dice']:.4f} "
        f"(Δ {hist['delta_best_minus_last']:+.4f}) | train_history.csv |")
    add(f"| 실사진 DS-16 devval Dice — argmax(=배포 디코드) | {argmax_row['dice_mean']:.4f} | n=5 |")
    add(f"| 실사진 Dice 최대 t={rec['dice_max_candidate']['t']} | "
        f"{rec['dice_max_candidate']['dice_mean']:.4f} | n=5 |")
    add(f"| 권고 t={rec['recommended']['t']} Dice / 건강 과검률 | "
        f"{rec['recommended']['dice_mean']:.4f} / {rec['recommended']['healthy_fp_rate']:.4f} | n=5 / n=151 |")
    add(f"| 면적비 MAE 최소 | {min(m['mae_pp'] for m in rec['table']):.4f} pp "
        f"(t={min(rec['table'], key=lambda m: m['mae_pp'])['t']}) | n=5 |")
    add(f"| 건강 잎 과검률(argmax) | {argmax_row['healthy_fp_rate']:.4f} "
        f"(Wilson 상한 {argmax_row['healthy_wilson_hi']:.4f}) | n=151 |")
    add(f"| 잎 내 픽셀 AUC 평균 / 최저 | {a2['ds16']['pixel_auc_mean']:.4f} / "
        f"{min(c['pixel_auc'] for c in a2['ds16']['per_case'] if c['pixel_auc'] is not None):.4f} | n=5 |")
    add(f"| last.pt 실사진 Dice | **미확인** | smp 미설치 |")
    add("")
    add("## 1. A1 — 체크포인트 선택(best.pt vs last.pt)")
    add("")
    add("### 1.1 체크포인트 사실")
    add("")
    add("| 파일 | epoch | 기록된 best(val Dice) | bad epochs | SHA-256(16) | bytes |")
    add("| --- | --- | --- | --- | --- | --- |")
    for name in ("best.pt", "last.pt"):
        c = ckpt[name]
        add(f"| {name} | {fmt(c.get('ep'))} | {fmt(c.get('best'), 6)} | {fmt(c.get('bad'))} | "
            f"`{c['sha256'][:16]}` | {c['size_bytes']} |")
    add("")
    add("### 1.2 train_history.csv 요약")
    add("")
    add(f"- 로그된 에폭 {hist['n_epochs_logged']}개 (에폭 {hist['first_epoch']}–{hist['last_epoch']}), "
        f"best epoch = **{hist['best_epoch']}** (val lesion Dice {hist['best_val_lesion_dice']:.6f}), "
        f"last epoch = {hist['last_epoch']} ({hist['last_val_lesion_dice']:.6f})")
    add(f"- best − last Dice = **{hist['delta_best_minus_last']:+.6f}**; "
        f"val_loss best {hist['best_val_loss']:.6f} vs last {hist['last_val_loss']:.6f}; "
        f"train_loss best {hist['best_train_loss']:.6f} vs last {hist['last_train_loss']:.6f}")
    add(f"- 에폭 30 이후 val Dice 표준편차 σ = {hist['plateau_val_dice_std']:.6f} "
        f"(구간 {hist['plateau_val_dice_min']:.6f}–{hist['plateau_val_dice_max']:.6f})")
    add(f"- best 대비 0.005 이내 에폭: {hist['epochs_within_0.005_of_best']}")
    add(f"- best 대비 1σ 이내 에폭 수: {len(hist['epochs_within_1sigma_of_best'])}개")
    add(f"- 최댓값 선택 편향 추정 σ·√(2 ln N) ≈ **{hist['argmax_selection_inflation_est']:.4f}** "
        f"(N={hist['n_epochs_logged']}) → 54개 에폭 중 최댓값을 고르는 것 자체가 "
        f"약 {hist['argmax_selection_inflation_est']:.4f}만큼 부풀려진 값일 수 있음")
    add(f"- last.pt의 `bad`={ckpt['last.pt'].get('bad')} → best 이후 개선 없이 "
        f"{ckpt['last.pt'].get('bad')}에폭이 지나 early stopping된 시점의 가중치")
    add("")
    add("### 1.3 ONNX 출처")
    add("")
    add(f"- `leaftrace_unet.onnx`는 **best.pt(에폭 44)** 에서 export됨 "
        f"(MODEL_MANIFEST `best_devval_lesion_dice` = {a1['onnx']['manifest_best_devval_lesion_dice']}, "
        f"에폭 44 값 {hist['best_val_lesion_dice']:.8f}와 일치, Gate D도 best.pt로 수행)")
    add("- 따라서 아래 A2의 실사진 수치는 **best.pt 계열의 수치**이며, last.pt 계열의 실사진 수치는 "
        "이 환경에서 측정되지 않았다.")
    add("")
    add("### 1.4 로컬 PyTorch 가용성 (의존성 변경 없이 탐지)")
    add("")
    found = a1["torch_interpreters_found"]
    add(f"- 탐지된 인터프리터 수: {len(found)}개, 그중 torch+numpy 보유: "
        f"{sum(1 for i in found if i.get('torch') and i.get('numpy'))}개, "
        f"torch+smp 동시 보유: {sum(1 for i in found if i.get('smp'))}개")
    for info in found:
        if info.get("torch"):
            add(f"  - `{info['executable']}` python {info.get('python')} / torch=True "
                f"/ smp={info.get('smp')}")
    add(f"  - 그 외 {sum(1 for i in found if not i.get('torch'))}개 인터프리터는 torch 없음(생략)")
    add(f"- `D:/LeafTrace/.venv`에는 torch·smp 없음(설치 금지 준수). "
        f"판정: **{a1['best_vs_last_real_unique_check']['reason']}**")
    probe = a1["torch_probe"]
    if probe.get("checkpoints"):
        add("")
        add("### 1.5 torch로 읽은 체크포인트 메타데이터")
        add("")
        add(f"- 실행 인터프리터: `{probe.get('interpreter')}` (torch {probe.get('torch_version')}, "
            f"smp={probe.get('has_smp')})")
        add("")
        add("| 파일 | ep | best | bad | encoder |")
        add("| --- | --- | --- | --- | --- |")
        for name, meta in probe["checkpoints"].items():
            add(f"| {name} | {fmt(meta.get('ep'))} | {fmt(meta.get('best'), 6)} | "
                f"{fmt(meta.get('bad'))} | {meta.get('encoder', '')} |")
    wd = probe.get("weight_delta")
    if wd:
        add("")
        add("### 1.6 가중치 변화량 (에폭 44 → 54, float 텐서만)")
        add("")
        add(f"- float 텐서 {wd['n_float_tensors']}개 중 {wd['changed_tensors']}개 값 변화, "
            f"키 순서 일치={wd['keys_match']}")
        add(f"- 평균 |Δw| = {wd['mean_abs_delta']:.8f}, 최대 |Δw| = {wd['max_abs_delta']:.6f}")
        add(f"- 상대 변화(평균 |Δw|/평균 |w|): 중앙값 {wd['median_rel_delta']:.6f}, "
            f"평균 {wd['mean_rel_delta']:.6f}, 최대 {wd['max_rel_delta']:.6f}")
        add(f"- 텐서별 코사인 유사도: 최소 {wd['min_cosine']:.6f}, 평균 {wd['mean_cosine']:.6f}")
        add("- 해석: 10에폭 추가 학습으로 가중치는 실제로 이동했지만(코사인 0.978 이상) "
            "BN running 통계가 상대적으로 크게 움직였고, val Dice는 오히려 소폭 하락했다. "
            "가중치가 '거의 같다'고 볼 수는 없으므로, 실사진에서의 우열은 직접 측정 없이 단정할 수 없다.")
    if probe.get("error"):
        add(f"- torch probe 오류: {probe['error']}")

    add("")
    add("### 1.7 best.pt vs last.pt 실사진(DS-16 devval 5장) 비교 상태")
    add("")
    add("| 체크포인트 | 실사진 Dice(측정) | 비고 |")
    add("| --- | --- | --- |")
    add("| best.pt (에폭 44, = ONNX) | {:.4f} (argmax, n=5) | A2 스윕에서 측정 |".format(
        argmax_row["dice_mean"]))
    add("| last.pt (에폭 54) | **미확인** | smp 미설치로 순전파 미실행 |")
    add("")
    add(f"- 같은 체크포인트의 학습 로그 val Dice({hist['best_val_lesion_dice']:.4f}, DS-18 devval 258장)와 "
        f"실사진 5장 Dice({argmax_row['dice_mean']:.4f})의 격차는 "
        f"{argmax_row['dice_mean'] - hist['best_val_lesion_dice']:+.4f}"
        f"(= {argmax_row['dice_mean']:.4f} − {hist['best_val_lesion_dice']:.4f}). "
        "val Dice는 실사진 적합도의 대리 지표로 쓰기 어렵다는 직접 근거다.")
    add("")
    add("### 1.8 A1 설계안 — 단계 3 재학습에 넣을 체크포인트 선택 로직")
    add("")
    desc = a1["design"]
    add("**선택 지표(1순위)**")
    add("")
    add(f"- `{desc['primary_metric']}` — DS-16 devval 실사진 5장에서 계산한 병반 Dice 평균 "
        "(디코드: `leaf = argmax>=1`, `lesion = argmax==2`, 즉 t=argmax). "
        "이 값이 현재 학습 로그(val Dice)과 독립적인 '실사진 적합' 신호다.")
    add("")
    add("**동률/tie-break 규칙**")
    add("")
    for rule in desc["tie_break_rules"]:
        add(f"- {rule}")
    add("")
    add("**안전 게이트**")
    add("")
    for gate in desc["gates"]:
        add(f"- {gate}")
    add("")
    add("**n=5 변동성 완화 옵션(권장 조합 포함)**")
    add("")
    for opt in desc["variance_mitigations"]:
        add(f"- **{opt['name']}**: {opt['detail']} — 비용/효과: {opt['tradeoff']}")
    add("")
    add("**코드 변경 위치(단계 3)**")
    add("")
    add("| 파일 | 함수/지점 | 변경 |")
    add("| --- | --- | --- |")
    for change in desc["code_changes"]:
        add(f"| `{change['file']}` | `{change['target']}` | {change['change']} |")
    add("")
    add("**현재 로직의 문제(근거)**")
    add("")
    for flaw in desc["current_flaws"]:
        add(f"- {flaw}")
    add("")

    add("## 2. A2 — 병반 확률 문턱값 t 스윕")
    add("")
    add("### 2.1 요약 비교표 (DS-16 devval n=5, 건강 잎 n=151)")
    add("")
    add("| t | Dice 평균 | Dice 최소 | 면적비 MAE(pp) | 면적비 AE 중앙값(pp) | Lin's CCC | 놓친 GT 비율 | "
        "과대예측 장수 | 건강 과검률(151) | Wilson 95% 상한 | 5% 게이트 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rec["table"]:
        gate = "pass" if row["healthy_pass_wilson_hi"] else ("point-only" if row["healthy_pass_point"] else "FAIL")
        add(f"| {row['t']} | {row['dice_mean']:.4f} | {row['dice_min']:.4f} | {row['mae_pp']:.4f} | "
            f"{row['median_ae_pp']:.4f} | {row['lins_ccc']:.4f} | {fmt(row['missed_gt_frac_mean'])} | "
            f"{row['over_pred_cases']} | {row['healthy_fp_rate']:.4f} | {row['healthy_wilson_hi']:.4f} | "
            f"{gate} |")
    add("")
    add("t 경로는 `lesion = leaf & (p_lesion >= t)`이고 argmax 경로는 `lesion = argmax==2`라, "
        "낮은 t에서는 argmax로는 탈락하던 픽셀(p_lesion이 2등)이 포함되어 마스크가 argmax보다 커질 수 있다. "
        "현행 러너의 `mask_mid`(GUI 표시·ratio 산정)는 argmax 경로다.")
    add("")
    add("### 2.2 건강 잎 과검률 분해 (t별)")
    add("")
    add("| t | DS-18 devval 건강(51) FP | rate | PV train 건강(100) FP | rate | 합계 FP | 합계 rate |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for t in [t_label(x) for x in THRESHOLDS]:
        a = a2["healthy"]["ds18_devval_healthy"]["by_t"][t]
        b = a2["healthy"]["pv_train_healthy"]["by_t"][t]
        c = a2["healthy"]["combined"]["by_t"][t]
        add(f"| {t} | {a['fp_count']}/{a2['healthy']['ds18_devval_healthy']['n']} | {a['fp_rate']:.4f} | "
            f"{b['fp_count']}/{a2['healthy']['pv_train_healthy']['n']} | {b['fp_rate']:.4f} | "
            f"{c['fp_count']}/{a2['healthy']['combined']['n']} | {c['fp_rate']:.4f} |")
    add("")
    add("### 2.3 장별 병반 Dice (t별)")
    add("")
    header = "| 장 | GT 면적비 % | " + " | ".join(t_label(t) for t in THRESHOLDS) + " |"
    add(header)
    add("| --- | --- | " + " | ".join("---" for _ in THRESHOLDS) + " |")
    for case in a2["ds16"]["per_case"]:
        cells = [case["by_t"][t_label(t)]["dice"] for t in THRESHOLDS]
        add(f"| {Path(case['key']).name} | {case['gt_ratio_pct']:.2f} | " +
            " | ".join(f"{c:.3f}" for c in cells) + " |")
    add("")
    add("### 2.4 과검/과소예측 구조 (argmax)")
    add("")
    add("| 장 | GT 면적비 % | 예측 면적비(argmax) % | 오차(pp) | 방향 |")
    add("| --- | --- | --- | --- | --- |")
    for case in a2["ds16"]["per_case"]:
        p = case["by_t"]["argmax"]["pred_ratio_pct"]
        err = p - case["gt_ratio_pct"]
        direction = "과대" if err > 0 else ("과소" if err < 0 else "일치")
        add(f"| {Path(case['key']).name} | {case['gt_ratio_pct']:.2f} | {p:.2f} | "
            f"{err:+.2f} | {direction} |")
    add("")
    add("면적비 MAE는 두 장(ds16_09 과소 −30.8pp, ds16_15 과대 +22.5pp)이 지배한다. "
        "즉 평균 오차 하나로는 '고면적 장에서 과소, 저면적 장에서 과대'라는 반대 방향 오차를 가린다. "
        "그래서 2.1표의 Dice(겹침)와 AE 중앙값을 함께 본다.")
    add("")
    add("### 2.5 병변 확률장 점검 (문턱값과 무관한 지표)")
    add("")
    add("| 장 | GT 병반 내 p_lesion 평균 | GT 건강엽부 p_lesion 평균 | 배경 p_lesion 평균 | 잎 내 픽셀 AUC |")
    add("| --- | --- | --- | --- | --- |")
    for case in a2["ds16"]["per_case"]:
        add(f"| {Path(case['key']).name} | {fmt(case['p2_mean_in_gt_lesion'])} | "
            f"{fmt(case['p2_mean_in_gt_healthy_leaf'])} | {fmt(case['p2_mean_in_background'])} | "
            f"{fmt(case['pixel_auc'])} |")
    add(f"| 평균 | | | | **{fmt(a2['ds16']['pixel_auc_mean'])}** |")
    add("")
    auc_cases = [c for c in a2["ds16"]["per_case"] if c["pixel_auc"] is not None]
    worst = min(auc_cases, key=lambda c: c["pixel_auc"]) if auc_cases else None
    if worst is not None:
        add(f"픽셀 AUC는 어떤 t를 골라도 도달할 수 있는 상한(순위 품질)을 보여준다. "
            f"최저 장은 {Path(worst['key']).name} (AUC {worst['pixel_auc']:.3f}, "
            f"GT 병반 내 p_lesion {fmt(worst['p2_mean_in_gt_lesion'])}, "
            f"GT 건강엽부 {fmt(worst['p2_mean_in_gt_healthy_leaf'])})로, "
            "병반 확률이 국소화되지 않아 t 조정으로는 Dice를 올릴 수 없다. "
            "반대로 ds16_09처럼 GT 병반 내 p_lesion 평균이 0.18에 그치는 장은 큰 병반에서 "
            "과소예측이 구조적이다(확률 자체가 낮아 t를 내려도 겹침이 제한된다).")
    add("")
    add("### 2.6 건강 잎 최악 사례 (argmax 비율 상위)")
    add("")
    add("| 표본 | 이미지 | argmax 병반 비율 % | t=0.30 비율 % |")
    add("| --- | --- | --- | --- |")
    for set_name, label in (("ds18_devval_healthy", "DS-18 devval"),
                            ("pv_train_healthy", "PV train")):
        for item in a2["healthy"][set_name].get("worst_cases", [])[:3]:
            add(f"| {label} | {Path(item['key']).name} | {item['argmax_ratio_pct']:.2f} | "
                f"{fmt(item['ratio_at_0.30_pct'], 2)} |")
    add("")
    add(f"- 분석 실패(잎 마스크 없음/면적 미달) 건수: "
        f"DS-18 {a2['healthy']['ds18_devval_healthy']['failed']}건, "
        f"PV {a2['healthy']['pv_train_healthy']['failed']}건")
    add("")
    add("### 2.7 최적 t 후보")
    add("")
    rcmd = rec["recommended"]
    dmax = rec["dice_max_candidate"]
    pb = rec["point_best"]
    if rcmd:
        add(f"- **권고 t = {rcmd['t']}** (건강 Wilson 상한 ≤ 5% 충족, Dice 최대값 대비 "
            f"{rec['mcid']} 이내 동률군 {rcmd['tied_within_mcid']} 중 가장 높은 t)")
        add(f"  - Dice {rcmd['dice_mean']:.4f} (최소 {rcmd['dice_min']:.4f}), "
            f"MAE {rcmd['mae_pp']:.4f}pp(중앙값 {rcmd['median_ae_pp']:.4f}), "
            f"CCC {rcmd['lins_ccc']:.4f}, 놓친 GT {fmt(rcmd['missed_gt_frac_mean'])}, "
            f"건강 과검률 {rcmd['healthy_fp_rate']:.4f} (상한 {rcmd['healthy_wilson_hi']:.4f})")
    else:
        add("- 건강 Wilson 상한 ≤ 5%를 만족하는 t가 없다.")
    if dmax:
        add(f"- Dice 단독 최대 t = {dmax['t']} — Dice {dmax['dice_mean']:.4f}, "
            f"MAE {dmax['mae_pp']:.4f}pp, CCC {dmax['lins_ccc']:.4f}, "
            f"건강 과검률 {dmax['healthy_fp_rate']:.4f} (상한 {dmax['healthy_wilson_hi']:.4f})")
    if pb:
        add(f"- 점추정 기준 최적 t = {pb['t']} — Dice {pb['dice_mean']:.4f}, "
            f"건강 과검률 {pb['healthy_fp_rate']:.4f}")
    add(f"- argmax 기준: Dice {argmax_row['dice_mean']:.4f}, MAE {argmax_row['mae_pp']:.4f}, "
        f"CCC {argmax_row['lins_ccc']:.4f}, 놓친 GT {fmt(argmax_row['missed_gt_frac_mean'])}, "
        f"건강 과검률 {argmax_row['healthy_fp_rate']:.4f} (상한 {argmax_row['healthy_wilson_hi']:.4f})")
    add(f"- 선택 규칙: {rec['selection_rule']}")
    add(f"- 면적 편향: {rec['area_bias_note']}")
    add("- 전제: 권고 t를 쓰려면 러너 `decode_unet_masks`의 `mask_mid`를 "
        "`pred==2` 대신 `leaf & (p_lesion>=t)`로 바꾸고, `mask_lo/mask_hi`의 0.65/0.35 기준도 함께 재정의해야 한다 "
        "(현행 코드는 argmax 기반).")
    add(f"- n=5 한계: {rec['n5_caveat']}")
    add("")

    add("## 3. 미확인·한계")
    add("")
    for item in report["unknowns"]:
        add(f"- {item}")
    add("")
    add("## 4. 재현성 메모")
    add("")
    add(f"- 스윕 argmax 경로가 배포 러너와 동일한지 검증: {a2['parity']['n_checked']}장에서 "
        f"최대 차이 {a2['parity']['max_abs_diff']} (일치={a2['parity']['matches_shipped_runner']})")
    add(f"- 이미지 로드/추론은 `work_size(limit={WORK_LONG_SIDE_PX})` → "
        f"{ONNX_INPUT_SIZE} 입력 → bilinear 업샘플. DS-16 패키지 이미지는 256×256 워크 이미지.")
    add(f"- 분할 CSV 해석: `{a2['healthy']['meta']['split_csv_used']}` 사용 "
        f"(요청 경로 중 없음: {a2['healthy']['meta']['split_csv_missing_expected']})")
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def a1_design() -> dict[str, Any]:
    """Concrete checkpoint-selection design for the stage-3 Kaggle retrain."""
    return {
        "primary_metric": "real_devval_lesion_dice (DS-16 devval 5장, argmax decode, 평균)",
        "tie_break_rules": [
            "ΔDice(최고 후보 − 차순위) < 0.02이면 동률로 간주한다: n=5 평균의 표준오차가 "
            "0.01~0.03 수준이라 이보다 작은 차이는 순위를 뒤집을 수 있다.",
            "동률이면 `real_devval_ratio_mae_pp`(실사진 면적비 MAE, 작을수록 좋음)가 낮은 체크포인트.",
            "그다음 `real_healthy_fp_rate`(DS-18 devval 건강 51장, ≤0.05)가 낮은 쪽.",
            "그다음 val_loss가 낮은 쪽, 마지막으로 더 늦은 epoch(가중치 이동이 안정적이고 "
            "early stopping 직전이 학습이 덜 끝난 상태를 피함).",
        ],
        "gates": [
            "건강 잎 과검률(DS-18 devval 건강 51장, DS-16 계열 아님) ≤ 5% — 후보에서 탈락시킨다.",
            "Gate D(ONNX parity max_abs_diff ≤ 1e-4, argmax 일치율 1.0)는 선택 후 export 단계에서 재확인.",
            "DS-17 val과 split=='val'/'test'는 선택·게이트 어디에도 쓰지 않는다(현행 유지).",
        ],
        "variance_mitigations": [
            {"name": "MCID tie 규칙", "detail": "0.02 미만 차이는 동률 처리(위 tie-break). "
             "5장 평균의 승자 편향을 없애지는 않지만 순위 과신을 막는다.",
             "tradeoff": "구현 1줄 수준, 비용 없음"},
            {"name": "top-k 에폭 가중 평균(SWA)", "detail": "real Dice 상위 k=3 에폭(예: 44·45·48) "
             "state_dict를 단순 평균해 후보 체크포인트로 추가 평가한다. 순수 가중치 평균이라 "
             "재학습이 필요 없고 예측 분산을 줄인다.",
             "tradeoff": "평가 1회 추가, 학습 비용 변화 없음"},
            {"name": "다중 디코드 평균", "detail": "t∈{0.30, 0.40}와 4방향 회전(D4) 평균 Dice로 "
             "예측측 변동을 줄인다. 표본(n=5) 분산은 줄지 않는다는 점을 명시한다.",
             "tradeoff": "추론 8배, devval 5장이라 비용 무시 가능"},
            {"name": "표본 확대(라벨링 선행)", "detail": "DS-16 held-out을 5장 → 10~15장으로 늘리면 "
             "표준오차가 약 1/√2~1/√3로 줄어든다. 라벨링이 선행 조건이며, 늘어난 장은 학습에서 계속 제외한다.",
             "tradeoff": "라벨링 공수 필요, 가장 확실한 분산 감소"},
            {"name": "이동평균 스무딩", "detail": "에폭별 real Dice를 3에폭 이동평균으로 안정화한 뒤 "
             "그 최댓값 시점을 고른다(단일 에폭 스파이크 선택 방지).",
             "tradeoff": "구현 소규모, 스파이크 과신 완화"},
        ],
        "code_changes": [
            {"file": "tools/phase4/train_unet_kaggle.py", "target": "evaluate",
             "change": "`tags: list[str] | None` 인자를 추가해 샘플별 source_type을 받고, "
                       "`full=1` 전체 지표와 함께 `source_type=='ds16'` 부분집합 지표"
                       "(dice/ratio_mae_pp)를 별도 키로 반환한다."},
            {"file": "tools/phase4/train_unet_kaggle.py", "target": "run_train (에폭 루프)",
             "change": "devval full=1 로더에서 ds16 5장을 골라 매 에폭 `real_lesion_dice`, "
                       "`real_ratio_mae_pp`를 계산하고 train_history.csv에 컬럼 2개를 추가한다. "
                       "동시에 DS-18 devval 건강 51장으로 `real_healthy_fp_rate`를 기록한다."},
            {"file": "tools/phase4/train_unet_kaggle.py", "target": "run_train (체크포인트 저장)",
             "change": "`--select-metric {val_dice,real_dice}` 옵션 추가(기본 real_dice). "
                       "선택 점수는 위 tie-break 규칙을 함수 `should_replace_best(current, candidate)`로 "
                       "분리해 단위 테스트 가능하게 한다. best.pt에는 `select_metric`, `real_dice`, "
                       "`real_dice_n`을 함께 저장한다."},
            {"file": "tools/phase4/train_unet_kaggle.py", "target": "run_export / MODEL_MANIFEST.json",
             "change": "`selection` 블록(사용 지표, n, 후보 수, ΔDice, tie-break 발동 여부)을 "
                       "manifest에 기록하고, export가 best.pt를 쓰는지 명시적으로 검증한다."},
            {"file": "tools/phase4/eval_unet_gates.py", "target": "새 서브커맨드 pick-ckpt",
             "change": "best.pt/last.pt/SWA 후보를 DS-16 devval 5장에서 일괄 평가해 표로 출력하는 "
                       "읽기 전용 CLI. 선택 로직을 학습 스크립트와 같은 함수로 공유한다."},
        ],
        "current_flaws": [
            "선택이 val Dice(argmax, 258장 devval) 단일 지표라 실사진 적합도와 무관하다: "
            "이번 실험에서 ONNX(=best.pt)는 GT 1.5~1.7% 장에서 24% 수준으로 과대예측했다.",
            "에폭 30 이후 val Dice 변동폭이 best−last 차이보다 커, 54개 에폭 최댓값 선택은 "
            "승자 편향을 포함한다(1.2절 추정치 참조).",
            "last.pt가 best.pt와 같은 지표로 비교된 적이 없어, '덜 학습된 모델을 export했을 가능성'을 "
            "배제할 근거가 없다(이 환경에서 smp가 없어 직접 확인 불가).",
            "patience가 best 기준으로 누적되어 last.pt가 best 이후 10에폭 뒤에 저장된다 — "
            "두 후보의 실사진 성능 차이를 매번 측정하지 않으면 어느 쪽이 나은지 알 수 없다.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Run A1 + A2 and write JSON/Markdown under the work directory."""
    parser = argparse.ArgumentParser(description="LeafTrace phase4 A1/A2 local experiment")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-json", default=str(WORK_DIR / "a1_a2_report.json"))
    parser.add_argument("--out-md", default=str(WORK_DIR / "a1_a2_report.md"))
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    started = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for path in (ONNX_PATH, BEST_PT, LAST_PT, HISTORY_CSV, MANIFEST_CSV, MODEL_MANIFEST):
        assert_safe_path(path)

    git_before = subprocess.run(
        ["git", "-C", str(REPO), "status", "--short"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    print("[1/5] A1: checkpoint + history inspection ...", flush=True)
    a1 = a1_block()

    print("[2/5] A2: DS-16 devval threshold sweep ...", flush=True)
    predictor = Predictor(ONNX_PATH, threads=args.threads)
    ds16 = eval_ds16(predictor)

    print("[3/5] A2: healthy-leaf false positives (151 leaves) ...", flush=True)
    healthy_items, healthy_meta = _healthy_items()
    healthy = eval_healthy(predictor, healthy_items)
    healthy["meta"] = healthy_meta

    print("[4/5] parity check vs shipped runner ...", flush=True)
    parity = parity_check(predictor, healthy_items[:3] + [
        {"key": c["key"], "path": str(PKG / c["key"]), "set": "ds16"} for c in ds16["per_case"][:3]
    ])

    recommendation = a2_recommendation(ds16["sweep"], healthy["combined"])

    git_after = subprocess.run(
        ["git", "-C", str(REPO), "status", "--short"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    safety = {
        "checks": [
            "D:/LeafTrace 저장소 파일 생성·수정·삭제 없음(git status before/after 비교)",
            "D:/LeafTrace_sealed, test_manifest_pending_seal, 03_ds17_val_20, 04_ds17_relabel 미접근"
            "(모든 입력 경로에 대해 assert_safe_path 선행)",
            "split=='val'/'test' 이미지 미사용: 건강 표본은 split=='train' & Tomato___healthy 100장, "
            "DS-18 건강은 devval 51장",
            "패키지 설치·git commit/push·Notion 쓰기 없음(uv 기존 .venv 그대로 사용)",
        ],
        "repo_files_modified": len([ln for ln in git_after.stdout.splitlines() if ln.strip()]),
        "git_status_before": git_before.stdout.strip(),
        "git_status_after": git_after.stdout.strip(),
    }

    report = {
        "experiment": "phase4_a1_a2_local",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": SEED,
        "healthy_sample_seed": HEALTHY_SAMPLE_SEED,
        "onnx_threads": args.threads,
        "run_wall_s": round(time.perf_counter() - started, 1),
        "machine": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "onnxruntime_version": ort.__version__,
            "numpy_version": np.__version__,
        },
        "inputs": {
            "onnx": str(ONNX_PATH),
            "best_pt": str(BEST_PT),
            "last_pt": str(LAST_PT),
            "history_csv": str(HISTORY_CSV),
            "manifest_csv": str(MANIFEST_CSV),
            "thresholds": [t_label(t) for t in THRESHOLDS],
        },
        "safety": safety,
        "a1": a1,
        "a2": {
            "ds16": ds16,
            "healthy": healthy,
            "parity": parity,
            "recommendation": recommendation,
        },
        "unknowns": [
            "last.pt(에폭 54)의 실사진 성능: 로컬에 segmentation_models_pytorch가 없고 설치가 금지되어 "
            "순전파를 실행하지 않았다. 가중치 메타데이터와 가중치 이동량만 확인했다.",
            "DS-16 devval 5장 평균 Dice의 신뢰구간: n=5에서 부트스트랩 구간 폭이 커, t 간 0.01~0.02 차이는 "
            "순위 근거로 부족하다.",
            "건강 과검률의 모집단 대표성: DS-18 devval 건강 51장은 합성 배경 계열이고, "
            "PlantVillage train 건강 100장은 실사진이지만 촬영 조건이 DS-16과 다르다.",
            "병반 Dice·면적비는 라벨된 실사진 5장에만 근거한다 — 병변 유형별(세균·조기·후기·점무늬·과실점무늬) "
            "일반화는 이 표본으로 판단할 수 없다.",
            "t 스윕의 병반 마스크는 `leaf & (p_lesion>=t)`이고 배포 러너의 `mask_mid`는 argmax라, "
            "권고 t를 제품 경로에 넣으려면 디코드 함수를 함께 바꿔야 한다.",
            "문턱값 t는 이 CPU의 FP32 ONNX·bilinear 업샘플 기준이다. INT8 모델이나 다른 업샘플 방식에서는 "
            "재측정이 필요하다.",
            "요청된 `D:/LeafTrace/data/split_v1_dev.csv`가 존재하지 않아 "
            "`D:/LeafTrace_work/phase1/split_v1_dev.csv`(test 행 0개 확인)로 대체했다.",
        ],
    }
    report["a1"]["design"] = a1_design()

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=lambda o: o.item()) + "\n",
        encoding="utf-8",
    )
    write_markdown(out_md, report)

    print("[5/5] written:")
    print(f"  json: {out_json}")
    print(f"  md  : {out_md}")
    print(f"  A1 best epoch={a1['history']['best_epoch']} last epoch={a1['history']['last_epoch']} "
          f"delta={a1['history']['delta_best_minus_last']:+.6f}")
    print(f"  A1 torch={a1['torch_available']} smp={a1['smp_available']} "
          f"direct_last_pt_inference={a1['best_vs_last_real_unique_check']['direct_last_pt_inference_done']}")
    print(f"  A2 argmax dice={recommendation['argmax_reference']['dice_mean']} "
          f"healthy_fp={recommendation['argmax_reference']['healthy_fp_rate']}")
    sb = recommendation["recommended"]
    print(f"  A2 recommended_t={None if sb is None else sb['t']} "
          f"dice={None if sb is None else sb['dice_mean']} "
          f"healthy_fp={None if sb is None else sb['healthy_fp_rate']} "
          f"tied={None if sb is None else sb['tied_within_mcid']}")
    print(f"  parity max_abs_diff={parity['max_abs_diff']}")
    print(f"  git status after: {safety['git_status_after']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

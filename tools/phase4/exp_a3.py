"""LeafTrace Phase 4 local experiment A3: rule (tomato_v1) + U-Net combination comparison.

Read-only with respect to the LeafTrace repo. No retraining.
Output: <LEAFTRACE_WORK>/phase4/exp_a1_a3/a3_report.json (override with --out-json).
Data used:
  * DS-16 devval 5 (package manifest source_type=='ds16' & split=='devval'),
    images/masks from phase1/gimp_labeling/02_ds16_train_20 matched by sha256.
  * Healthy: split_v1_dev.csv split=='train' Tomato___healthy, 100 leaves
    (sorted by relpath, random.Random(20261127).shuffle) + DS-18 devval healthy (package).
Never touched: DS-17 val (03_ds17_val_20), split=='val'/'test' images, LeafTrace_sealed.

The 2026-12-04 run that produced the evidence report is kept unchanged in
docs/evidence/phase4/2026-12-04_exp_a1_a3/run_a3.py.

Usage: uv run python tools/phase4/exp_a3.py
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

if __package__ in (None, ""):  # direct `python tools/phase4/...` run: make `tools` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from leaftrace.constants import MIN_LEAF_AREA_RATIO, SEED, WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.pipeline import load_profile
from leaftrace.evalkit import binary_dice, lins_ccc, load_manual_mask_012, wilson_ci
from leaftrace.paths import data_root, repo_root, work_root
from leaftrace.unet import preprocess_unet_rgb
from leaftrace.unet.ort_runner import softmax_logits
from tools.phase4.eval_unet_gates import _assert_safe_path
from tools.phase4.eval_unet_gates import _fit_mask as fit

try:  # shared hashing module (helper consolidation); older trees keep it in ort_runner
    from leaftrace.hashing import sha256_file
except ImportError:  # pragma: no cover - removed once the shared module is on main
    from leaftrace.unet.ort_runner import _sha256_file as sha256_file

REPO = repo_root()
WORK = work_root()
OUT_DIR = WORK / "phase4" / "exp_a1_a3"
PROFILE = REPO / "profiles" / "tomato_v1.json"
MODEL = WORK / "phase4" / "kaggle_out" / "phase4" / "leaftrace_unet.onnx"
PKG = WORK / "phase4" / "package" / "leaftrace-train"
DS16_DIR = WORK / "phase1" / "gimp_labeling" / "02_ds16_train_20"
SPLIT_CSV = WORK / "phase1" / "split_v1_dev.csv"
PV_DIR = data_root() / "raw" / "ds01_plantvillage" / "color"
HEALTHY_N = 100
FP_CUT = 1.0
# On top of the shared sealed/relabel guard, A3 must never see DS-17 val.
EXTRA_FORBIDDEN_TOKENS = ("03_ds17_val_20",)

COMBOS = [
    ("1_rule", "python_rule 단독 (규칙 잎 + 규칙 병반)"),
    ("2_unet", "python_unet 단독 (argmax)"),
    ("3_unetleaf_rulelesion", "U-Net 잎 + 규칙 병반(U-Net 잎 안에서 detect_lesions)"),
    ("4a_union@unetleaf", "OR: U-Net 병반 ∪ 규칙 병반(U-Net 잎 기준), 잎=U-Net"),
    ("4b_union@ruleleaf", "OR: U-Net 병반 ∪ 규칙 병반(규칙 잎 기준), 잎=규칙"),
    ("5a_inter@unetleaf", "AND: U-Net 병반 ∩ 규칙 병반(U-Net 잎 기준), 잎=U-Net"),
    ("5b_inter@ruleleaf", "AND: U-Net 병반 ∩ 규칙 병반(규칙 잎 기준), 잎=규칙"),
    ("B1_unet_t0.10", "보너스: U-Net 잎 안 p_lesion>=0.10"),
    ("B2_unet_t0.15", "보너스: U-Net 잎 안 p_lesion>=0.15"),
    ("B3_union_t0.10@unetleaf", "보너스: (p_lesion>=0.10) ∪ 규칙 병반(U-Net 잎), 잎=U-Net"),
    ("B4_union_t0.15@unetleaf", "보너스: (p_lesion>=0.15) ∪ 규칙 병반(U-Net 잎), 잎=U-Net"),
    ("B5_wavg0.5_thr0.30@unetleaf",
     "보너스: 가중 0.5*p_lesion + 0.5*규칙(0/1) >= 0.30 (규칙 화소는 항상 포함, 그 밖은 p>=0.60), 잎=U-Net"),
]
# stage composition used for timing of each combo
STAGES = {
    "1_rule": ("lab", "rule_leaf", "rule_les_rl"),
    "2_unet": ("unet",),
    "3_unetleaf_rulelesion": ("unet", "lab", "rule_les_ul"),
    "4a_union@unetleaf": ("unet", "lab", "rule_les_ul"),
    "4b_union@ruleleaf": ("unet", "lab", "rule_leaf", "rule_les_rl"),
    "5a_inter@unetleaf": ("unet", "lab", "rule_les_ul"),
    "5b_inter@ruleleaf": ("unet", "lab", "rule_leaf", "rule_les_rl"),
    "B1_unet_t0.10": ("unet",),
    "B2_unet_t0.15": ("unet",),
    "B3_union_t0.10@unetleaf": ("unet", "lab", "rule_les_ul"),
    "B4_union_t0.15@unetleaf": ("unet", "lab", "rule_les_ul"),
    "B5_wavg0.5_thr0.30@unetleaf": ("unet", "lab", "rule_les_ul"),
}


def safe(p: Path) -> Path:
    """Shared sealed/relabel guard plus the DS-17 val exclusion of this experiment."""
    _assert_safe_path(p)
    s = str(p).replace("\\", "/").lower()
    for t in EXTRA_FORBIDDEN_TOKENS:
        if t in s:
            raise PermissionError(f"forbidden path: {p}")
    return p


class Engine:
    def __init__(self) -> None:
        self.profile = load_profile(PROFILE)
        so = ort.SessionOptions()
        self.sess = ort.InferenceSession(str(MODEL), sess_options=so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def run(self, rgb: np.ndarray) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
        """Return combo -> (leaf, lesion) at work resolution, plus stage timings (ms)."""
        src = np.ascontiguousarray(rgb, dtype=np.uint8)
        h0, w0 = src.shape[:2]
        tw, th = work_size(w0, h0, limit=WORK_LONG_SIDE_PX)
        work = resize_area_int(src, tw, th) if (tw, th) != (w0, h0) else src
        t: dict[str, float] = {}

        t0 = time.perf_counter()
        x = preprocess_unet_rgb(work)
        p = softmax_logits(self.sess.run(None, {self.inp: x})[0])
        up = np.stack([cv2.resize(np.ascontiguousarray(p[k]), (tw, th), interpolation=cv2.INTER_LINEAR)
                       for k in range(3)])
        pred = up.argmax(0)
        leaf_u = pred >= 1
        les_u = pred == 2
        p_les = up[2]
        t["unet"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        lab = rgb_to_lab(work)
        t["lab"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        leaf_r = segment_leaf(work, lab, method="border_mad16").mask
        t["rule_leaf"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        les_r = detect_lesions(lab, leaf_r, self.profile).mask_mid & leaf_r
        t["rule_les_rl"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        les_ru = detect_lesions(lab, leaf_u, self.profile).mask_mid & leaf_u
        t["rule_les_ul"] = (time.perf_counter() - t0) * 1e3

        out = {
            "1_rule": (leaf_r, les_r),
            "2_unet": (leaf_u, les_u),
            "3_unetleaf_rulelesion": (leaf_u, les_ru),
            "4a_union@unetleaf": (leaf_u, les_u | les_ru),
            "4b_union@ruleleaf": (leaf_r, (les_u | les_r) & leaf_r),
            "5a_inter@unetleaf": (leaf_u, les_u & les_ru),
            "5b_inter@ruleleaf": (leaf_r, les_u & les_r),
            "B1_unet_t0.10": (leaf_u, leaf_u & (p_les >= 0.10)),
            "B2_unet_t0.15": (leaf_u, leaf_u & (p_les >= 0.15)),
            "B3_union_t0.10@unetleaf": (leaf_u, (leaf_u & (p_les >= 0.10)) | les_ru),
            "B4_union_t0.15@unetleaf": (leaf_u, (leaf_u & (p_les >= 0.15)) | les_ru),
            "B5_wavg0.5_thr0.30@unetleaf": (leaf_u, leaf_u & ((0.5 * p_les + 0.5 * les_ru) >= 0.30)),
        }
        return out, t


def leaf_ok(leaf: np.ndarray) -> bool:
    n = int(leaf.sum())
    return n > 0 and n >= MIN_LEAF_AREA_RATIO * leaf.size


def ratio(leaf: np.ndarray, les: np.ndarray) -> float | None:
    if not leaf_ok(leaf):
        return None
    return 100.0 * float((les & leaf).sum()) / float(leaf.sum())


def load_ds16_devval() -> list[dict]:
    devval = {r["source_sha256"]: r for r in csv.DictReader(safe(PKG / "manifest.csv").open(encoding="utf-8"))
              if r["source_type"] == "ds16" and r["split"] == "devval"}
    rows = list(csv.DictReader(safe(DS16_DIR / "mapping.csv").open(encoding="utf-8")))
    out = []
    for r in rows:
        if r["sha256"] not in devval:
            continue
        assert r.get("split") not in ("val", "test")
        img = safe(DS16_DIR / "images" / r["work_image"])
        rgb = load_image_srgb(img).rgb
        gt = load_manual_mask_012(safe(DS16_DIR / "masks" / r["expected_mask"]))
        if rgb.shape[:2] != gt.shape:
            rgb = cv2.resize(rgb, gt.shape[::-1], interpolation=cv2.INTER_AREA)
        out.append({"key": r["work_image"], "rgb": rgb, "gt": gt, "sha256": r["sha256"]})
    assert len(out) == 5, f"expected 5 DS-16 devval cases, got {len(out)}"
    return out


def load_healthy() -> tuple[list[tuple[str, Path]], list[tuple[str, Path]], int]:
    rows = list(csv.DictReader(safe(SPLIT_CSV).open(encoding="utf-8")))
    hl = sorted([r for r in rows if r["split"] == "train" and r["class"] == "Tomato___healthy"],
                key=lambda r: r["relpath"])
    rng = random.Random(SEED)
    rng.shuffle(hl)
    train = [(r["relpath"], safe(PV_DIR / r["relpath"])) for r in hl[:HEALTHY_N]]
    split_of = {r["relpath"]: r["split"] for r in rows}
    ds18 = []
    for r in csv.DictReader(safe(PKG / "manifest.csv").open(encoding="utf-8")):
        if r["source_type"] == "ds18_healthy" and r["split"] == "devval":
            assert split_of.get(r["source_relpath"]) == "train", r["source_relpath"]
            ds18.append((r["source_relpath"], safe(PKG / r["image"])))
    overlap = len({k for k, _ in train} & {k for k, _ in ds18})
    return train, ds18, overlap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LeafTrace phase4 A3 rule + U-Net combinations")
    parser.add_argument("--out-json", default=str(OUT_DIR / "a3_report.json"))
    args = parser.parse_args(argv)
    out_json = safe(Path(args.out_json))
    eng = Engine()
    timings: dict[str, list[float]] = {c: [] for c, _ in COMBOS}

    def record_t(t: dict[str, float]) -> None:
        for c, _ in COMBOS:
            timings[c].append(sum(t[s] for s in STAGES[c]))

    # warm-up (not timed)
    eng.run(np.full((256, 256, 3), 120, np.uint8))

    # ---- DS-16 devval 5
    cases = load_ds16_devval()
    per_case: dict[str, list[dict]] = {c: [] for c, _ in COMBOS}
    for cs in cases:
        masks, t = eng.run(cs["rgb"])
        record_t(t)
        for c, _ in COMBOS:
            leaf, les = masks[c]
            gt = fit(cs["gt"], leaf.shape)
            gl, gles = gt >= 1, gt == 2
            g_ratio = 100.0 * gles.sum() / max(1, gl.sum())
            if not leaf_ok(leaf):
                row = {"leaf_dice": 0.0, "lesion_dice": 0.0, "pred_ratio_pct": None,
                       "abs_err_pp": 100.0, "missed_gt_frac": 1.0, "failed": True}
            else:
                eff = les & leaf
                pr = ratio(leaf, les)
                row = {"leaf_dice": binary_dice(leaf, gl), "lesion_dice": binary_dice(eff, gles),
                       "pred_ratio_pct": pr, "abs_err_pp": abs(pr - g_ratio),
                       "missed_gt_frac": float((gles & ~eff).sum() / max(1, gles.sum())), "failed": False}
            row.update({"key": cs["key"], "gt_ratio_pct": float(g_ratio)})
            per_case[c].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    ds16 = {}
    for c, _ in COMBOS:
        rows = per_case[c]
        gts = [r["gt_ratio_pct"] for r in rows]
        prs = [0.0 if r["pred_ratio_pct"] is None else r["pred_ratio_pct"] for r in rows]
        ds16[c] = {
            "n": len(rows),
            "leaf_dice_mean": round(float(np.mean([r["leaf_dice"] for r in rows])), 4),
            "lesion_dice_mean": round(float(np.mean([r["lesion_dice"] for r in rows])), 4),
            "ratio_mae_pp": round(float(np.mean([r["abs_err_pp"] for r in rows])), 3),
            "lins_ccc": round(lins_ccc(gts, prs), 4),
            "missed_gt_frac_mean": round(float(np.mean([r["missed_gt_frac"] for r in rows])), 4),
            "failed": sum(r["failed"] for r in rows),
            "per_case": rows,
        }

    # ---- healthy
    train_h, ds18_h, overlap = load_healthy()
    healthy: dict[str, dict] = {}
    hres: dict[str, dict[str, list]] = {c: {"train100": [], "ds18_devval": []} for c, _ in COMBOS}
    for subset, items in (("train100", train_h), ("ds18_devval", ds18_h)):
        for key, path in items:
            try:
                rgb = load_image_srgb(path).rgb
                masks, t = eng.run(rgb)
                record_t(t)
            except Exception as exc:  # noqa: BLE001 - any analysis failure counts as FP
                for c, _ in COMBOS:
                    hres[c][subset].append({"key": key, "ratio_pct": None, "error": str(exc)[:120]})
                continue
            for c, _ in COMBOS:
                leaf, les = masks[c]
                r = ratio(leaf, les)
                hres[c][subset].append({"key": key, "ratio_pct": None if r is None else round(r, 4)})
    for c, _ in COMBOS:
        blk = {}
        for subset in ("train100", "ds18_devval", "all"):
            rows = hres[c]["train100"] + hres[c]["ds18_devval"] if subset == "all" else hres[c][subset]
            fails = sum(r["ratio_pct"] is None for r in rows)
            fp = sum(r["ratio_pct"] is None or r["ratio_pct"] > FP_CUT for r in rows)
            rate, lo, hi = wilson_ci(fp, len(rows))
            rs = [r["ratio_pct"] for r in rows if r["ratio_pct"] is not None]
            blk[subset] = {"n": len(rows), "fp": fp, "failed": fails, "fp_rate": round(rate, 4),
                           "wilson95": [round(lo, 4), round(hi, 4)],
                           "ratio_median_pct": round(float(np.median(rs)), 4) if rs else None,
                           "ratio_p90_pct": round(float(np.percentile(rs, 90)), 4) if rs else None}
        healthy[c] = blk

    speed = {c: {"n_images": len(v), "mean_ms": round(float(np.mean(v)), 2),
                 "p50_ms": round(float(np.median(v)), 2), "p90_ms": round(float(np.percentile(v, 90)), 2)}
             for c, v in timings.items()}

    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    report = {
        "experiment": "phase4_A3_rule_unet_combination",
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo_head": head,
        "model": {"path": str(MODEL), "sha256": sha256_file(MODEL)},
        "profile": {"path": str(PROFILE), "sha256": sha256_file(PROFILE), "version": eng.profile.version},
        "platform": {"python": sys.version.split()[0], "os": platform.platform(), "cpu": platform.processor(),
                     "onnxruntime": ort.__version__, "providers": ["CPUExecutionProvider"]},
        "protocol": {
            "ds16_devval": "package manifest ds16&devval (5); GT 0/128/255 nearest-resized to work res (long side<=1024)",
            "healthy_train100": f"split_v1_dev.csv split==train Tomato___healthy, sorted relpath, random.Random({SEED}).shuffle, first {HEALTHY_N}",
            "healthy_ds18_devval": "package manifest ds18_healthy&devval (source PV split==train verified)",
            "healthy_overlap_train100_ds18": overlap,
            "fp_rule": f"ratio_pct > {FP_CUT}% or analysis failure (no_leaf / leaf < {MIN_LEAF_AREA_RATIO:.0%} of image)",
            "rule_lesion": "detect_lesions(...).mask_mid with frozen tomato_v1 profile",
            "unet_lesion": "argmax==2 after bilinear upsampling of softmax to work res",
            "timing": "per-image CPU ms = sum of stage timings (unet: preprocess+ORT+softmax+upsample; lab; rule_leaf; rule lesion); excludes decode; warm-up 1 run excluded",
            "not_used": "DS-17 val (03_ds17_val_20), split==val/test, LeafTrace_sealed",
        },
        "combos": {c: d for c, d in COMBOS},
        "ds16_devval": ds16,
        "healthy": healthy,
        "healthy_per_image": hres,
        "speed": speed,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # concise console summary
    print(f"{'combo':32s} leafD  lesD   MAEpp  CCC    miss   FP_tr100 FP_ds18 FP_all  mean_ms p50_ms")
    for c, _ in COMBOS:
        d, h, s = ds16[c], healthy[c], speed[c]
        print(f"{c:32s} {d['leaf_dice_mean']:.3f}  {d['lesion_dice_mean']:.3f}  {d['ratio_mae_pp']:6.2f} "
              f"{d['lins_ccc']:6.3f} {d['missed_gt_frac_mean']:.3f}  {h['train100']['fp']:3d}/{h['train100']['n']:<4d}"
              f" {h['ds18_devval']['fp']:3d}/{h['ds18_devval']['n']:<3d} {h['all']['fp_rate']:.3f}  "
              f"{s['mean_ms']:7.1f} {s['p50_ms']:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

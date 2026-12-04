"""Phase 4 U-Net diagnostic: lesion probability threshold sweep + missed-pixel colour.

Read-only. Evaluates DS-16 (devval 5 unseen / train 15 seen) and DS-17 val 20.
val20 numbers are diagnostic only and must not be used to choose a threshold.
Usage: python diag_unet_threshold.py <model.onnx> <out.json>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from leaftrace.core.io import load_image_srgb
from leaftrace.evalkit import load_manual_mask_012
from leaftrace.unet import preprocess_unet_rgb
from leaftrace.unet.ort_runner import softmax_logits

GIMP = Path("D:/LeafTrace_work/phase1/gimp_labeling")
PKG = Path("D:/LeafTrace_work/phase4/package/leaftrace-train")
THRS = ["argmax", 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05]


def lab_std(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def load_cases(folder: Path, devval_shas: set[str] | None) -> list[dict]:
    rows = list(csv.DictReader((folder / "mapping.csv").open(encoding="utf-8")))
    out = []
    for r in rows:
        assert r.get("split") != "test"
        img = folder / "images" / r["work_image"]
        msk = folder / "masks" / r["expected_mask"]
        if not (img.is_file() and msk.is_file()):
            continue
        sub = "val"
        if devval_shas is not None:
            sub = "devval_unseen" if r["sha256"] in devval_shas else "train_seen"
        out.append({"key": r["work_image"], "sub": sub, "rgb": load_image_srgb(img).rgb,
                    "gt": load_manual_mask_012(msk)})
    return out


def main() -> int:
    model, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    devval = {r["source_sha256"] for r in csv.DictReader((PKG / "manifest.csv").open(encoding="utf-8"))
              if r["source_type"] == "ds16" and r["split"] == "devval"}
    cases = load_cases(GIMP / "02_ds16_train_20", devval) + load_cases(GIMP / "03_ds17_val_20", None)

    per_case = []
    for c in cases:
        rgb, gt = c["rgb"], c["gt"]
        h, w = gt.shape
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        logits = sess.run(None, {sess.get_inputs()[0].name: preprocess_unet_rgb(rgb)})[0]
        p = softmax_logits(logits)
        p = p[0] if p.ndim == 4 else p
        up = np.stack([cv2.resize(np.ascontiguousarray(p[k]), (w, h), interpolation=cv2.INTER_LINEAR)
                       for k in range(3)])
        pred = up.argmax(0)
        leaf = pred >= 1
        gt_les = gt == 2
        row = {"key": c["key"], "sub": c["sub"], "gt_ratio_pct": round(100 * gt_les.sum() / max(1, (gt >= 1).sum()), 2)}
        for t in THRS:
            les = (pred == 2) if t == "argmax" else (leaf & (up[2] >= t))
            row[f"dice@{t}"] = round(dice(les, gt_les), 4)
            row[f"pred_ratio@{t}"] = round(100 * les.sum() / max(1, leaf.sum()), 2)
        lab = lab_std(rgb)
        miss = gt_les & (pred != 2)
        hit = gt_les & (pred == 2)
        for name, m in (("missed", miss), ("hit", hit)):
            if m.sum() > 0:
                v = lab[m]
                row[f"{name}_px"] = int(m.sum())
                row[f"{name}_Lab_mean"] = [round(float(x), 1) for x in v.mean(0)]
                row[f"{name}_yellowish_frac"] = round(float(((v[:, 2] > 25) & (v[:, 1] < 12)).mean()), 3)
        row["missed_frac_of_gt"] = round(float(miss.sum() / max(1, gt_les.sum())), 3)
        per_case.append(row)

    summary = {}
    for sub in ("devval_unseen", "train_seen", "val"):
        rows = [r for r in per_case if r["sub"] == sub]
        s = {"n": len(rows)}
        for t in THRS:
            s[f"dice@{t}"] = round(float(np.mean([r[f"dice@{t}"] for r in rows])), 4)
        s["under_pred_cases(argmax)"] = sum(r["pred_ratio@argmax"] < r["gt_ratio_pct"] for r in rows)
        s["missed_frac_of_gt_mean"] = round(float(np.mean([r["missed_frac_of_gt"] for r in rows])), 3)
        ms = [r["missed_yellowish_frac"] for r in rows if "missed_yellowish_frac" in r]
        hs = [r["hit_yellowish_frac"] for r in rows if "hit_yellowish_frac" in r]
        s["missed_yellowish_frac_mean"] = round(float(np.mean(ms)), 3) if ms else None
        s["hit_yellowish_frac_mean"] = round(float(np.mean(hs)), 3) if hs else None
        ml = [r["missed_Lab_mean"] for r in rows if "missed_Lab_mean" in r]
        hl = [r["hit_Lab_mean"] for r in rows if "hit_Lab_mean" in r]
        s["missed_Lab_mean"] = [round(float(x), 1) for x in np.mean(ml, 0)] if ml else None
        s["hit_Lab_mean"] = [round(float(x), 1) for x in np.mean(hl, 0)] if hl else None
        summary[sub] = s

    # Synthetic DS-18 training lesions vs real GT lesions: colour of lesion-class pixels.
    rng = np.random.default_rng(20261204)
    rows = [r for r in csv.DictReader((PKG / "manifest.csv").open(encoding="utf-8"))
            if r["source_type"].startswith("ds18") and r["full"] == "1"]
    pick = rng.choice(len(rows), size=min(200, len(rows)), replace=False)
    syn = []
    for i in pick:
        r = rows[int(i)]
        m = cv2.imread(str(PKG / r["mask"]), cv2.IMREAD_GRAYSCALE)
        if m is None or not (m == 2).any():
            continue
        im = cv2.cvtColor(cv2.imread(str(PKG / r["image"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        syn.append(lab_std(im)[m == 2])
    syn_v = np.concatenate(syn)
    real_v = np.concatenate([lab_std(cv2.resize(c["rgb"], c["gt"].shape[::-1], interpolation=cv2.INTER_AREA)
                                     if c["rgb"].shape[:2] != c["gt"].shape else c["rgb"])[c["gt"] == 2]
                             for c in cases if c["sub"] != "val"])
    def stats(v):
        return {"Lab_mean": [round(float(x), 1) for x in v.mean(0)],
                "yellowish_frac": round(float(((v[:, 2] > 25) & (v[:, 1] < 12)).mean()), 3),
                "dark_frac(L<35)": round(float((v[:, 0] < 35).mean()), 3)}
    colour = {"synthetic_ds18_lesion_px": stats(syn_v), "real_ds16_gt_lesion_px": stats(real_v),
              "n_synthetic_images": len(syn)}

    out = {"model": model.name, "thresholds": THRS, "summary": summary, "lesion_colour": colour,
           "per_case": per_case,
           "note": "val rows are diagnostic only; never select a threshold on val."}
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=lambda o: o.item()) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "lesion_colour": colour}, ensure_ascii=False, indent=1, default=lambda o: o.item()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

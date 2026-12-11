# 2차 스모크 로컬 평가: 겹 0(19장)에서 교사 vs C3 겹0 모델(C3_f0 last)을 같은 코드로 비교, 건강 devval 48장 과검.
# 정의는 trackC/eval_oof.py와 같다(256 격자, Dice는 병반, MAE는 잎 대비 병반 비율 pp, 작은 병반 < 64 px, 띠 3 px).
import json, sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\LeafTrace\src")
sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import leaf_boundary_band, predict_probs_work  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / (sys.argv[1] if len(sys.argv) > 1 else "result")
fold = json.loads((HERE / "data" / "folds.json").read_text())
names = sorted(n for n, f in fold.items() if f == 0)
C3F0 = r"D:\LeafTrace_work\trackC\out\C3_f0\leaftrace_unet_last.onnx"
sess = ort.InferenceSession(C3F0, providers=["CPUExecutionProvider"])


def c3(rgb):
    _, p = predict_probs_work(sess, rgb, (256, 256))
    return p.argmax(0).astype(np.uint8)


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return None if s == 0 else 2.0 * int((a & b).sum()) / s


def metrics(preds):
    ds, errs, band_gt, band_tp, sm_gt, sm_tp, sm_n, sm_hit, per = [], [], 0, 0, 0, 0, 0, 0, []
    for n in names:
        gt = cv2.imread(str(HERE / "data" / "real" / f"{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
        pr = preds[n]
        gl, gs, pl, ps = gt >= 1, gt == 2, pr >= 1, pr == 2
        d = dice(gs, ps)
        gr = 100.0 * gs.sum() / max(1, gl.sum())
        prr = 100.0 * ps.sum() / pl.sum() if pl.sum() else None
        e = abs(prr - gr) if prr is not None else 100.0
        if d is not None:
            ds.append(d)
        errs.append(e)
        band = leaf_boundary_band(gl, 3)
        band_gt += int((gs & band).sum())
        band_tp += int((gs & band & ps).sum())
        k, lab, st, _ = cv2.connectedComponentsWithStats(gs.astype(np.uint8), connectivity=8)
        for c in range(1, k):
            if st[c, cv2.CC_STAT_AREA] < 64:
                comp = lab == c
                sm_gt += int(comp.sum())
                tp = int((comp & ps).sum())
                sm_tp += tp
                sm_n += 1
                sm_hit += int(tp > 0)
        per.append({"name": n, "dice": None if d is None else round(d, 4), "gt": round(float(gr), 2),
                    "pred": None if prr is None else round(float(prr), 2), "err": round(float(e), 2),
                    "pred_over_gt": None if prr is None or gr == 0 else round(float(prr / gr), 3)})
    return {"dice": round(float(np.mean(ds)), 4), "mae_pp": round(float(np.mean(errs)), 3),
            "band3_recall": round(band_tp / max(1, band_gt), 4), "small_px_recall": round(sm_tp / max(1, sm_gt), 4),
            "small_comp_hit": round(sm_hit / max(1, sm_n), 4), "small_components": sm_n, "per_image": per}


teacher = {n: cv2.imread(str(R / "fold0" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n in names}
c3p = {n: c3(cv2.cvtColor(cv2.imread(str(HERE / "data" / "real" / f"{n}_image.png")), cv2.COLOR_BGR2RGB)) for n in names}
out = {"teacher": metrics(teacher), "c3_f0_last": metrics(c3p)}
fp = {"teacher": 0, "c3_f0_last": 0}
for p in sorted((HERE / "data" / "healthy_eval").glob("*.png")):
    t = cv2.imread(str(R / "healthy_eval" / p.name), cv2.IMREAD_GRAYSCALE)
    c = c3(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    for k, m in (("teacher", t), ("c3_f0_last", c)):
        fp[k] += int(100.0 * (m == 2).sum() / max(1, (m >= 1).sum()) > 1.0)
for k in fp:
    out[k]["healthy_fp_over_1pct"] = f"{fp[k]}/48"
# 세균반점 과소 추정: 겹 0의 Bacterial_spot 사진에서 예측/정답 비율
disease = {r["image"].split("/")[-1].removesuffix(".png"): r["disease"] for r in
           __import__("csv").DictReader(open(r"D:\LeafTrace_work\trackC\packages\cv_split.csv", encoding="utf-8"))}
for k in ("teacher", "c3_f0_last"):
    bs = [p for p in out[k]["per_image"] if disease.get(p["name"]) == "Tomato___Bacterial_spot"]
    out[k]["bacterial_spot"] = {"n": len(bs), "mean_err_pp": round(float(np.mean([p["err"] for p in bs])), 2) if bs else None,
                                "mean_pred_minus_gt_pp": round(float(np.mean([(p["pred"] or 0) - p["gt"] for p in bs])), 2) if bs else None}
(HERE / "eval2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "per_image"})

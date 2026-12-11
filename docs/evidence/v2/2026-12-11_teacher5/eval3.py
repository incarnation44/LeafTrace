# 1단계 교사 5겹 OOF 평가. 같은 겹의 C3 모델(trackC/out/C3_f{k}/leaftrace_unet_last.onnx)과 같은 코드로 비교.
# 정의는 trackC/eval_oof.py, 2차 스모크 eval2.py와 같다. 교사는 argmax와 임계값 규칙(rule) 두 판정을 모두 낸다.
# 95% 신뢰구간: 사진 95장 단위 부트스트랩(10,000회, 시드 20261211), 교사 − C3 차이.
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\LeafTrace\src")
sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import leaf_boundary_band, predict_probs_work  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / "result"
fold = json.loads((HERE / "data" / "folds.json").read_text())
disease = {Path(r["image"]).stem: r["disease"].replace("Tomato___", "") for r in
           csv.DictReader(open(r"D:\LeafTrace_work\trackC\packages\cv_split.csv", encoding="utf-8"))}
sess = {k: ort.InferenceSession(rf"D:\LeafTrace_work\trackC\out\C3_f{k}\leaftrace_unet_last.onnx",
                                providers=["CPUExecutionProvider"]) for k in range(5)}


def c3(k, rgb):
    _, p = predict_probs_work(sess[k], rgb, (256, 256))
    return p.argmax(0).astype(np.uint8)


def rgb_of(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def ratio(m):
    return 100.0 * (m == 2).sum() / max(1, (m >= 1).sum())


def per_image(n, pr):
    gt = cv2.imread(str(HERE / "data" / "real" / f"{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
    gl, gs, pl, ps = gt >= 1, gt == 2, pr >= 1, pr == 2
    s = int(gs.sum()) + int(ps.sum())
    d = None if s == 0 else 2.0 * int((gs & ps).sum()) / s
    gr = 100.0 * gs.sum() / max(1, gl.sum())
    prr = 100.0 * ps.sum() / pl.sum() if pl.sum() else None
    band = leaf_boundary_band(gl, 3)
    k, lab, st, _ = cv2.connectedComponentsWithStats(gs.astype(np.uint8), connectivity=8)
    sm_gt = sm_tp = sm_n = sm_hit = 0
    for c in range(1, k):
        if st[c, cv2.CC_STAT_AREA] < 64:
            comp = lab == c
            tp = int((comp & ps).sum())
            sm_gt += int(comp.sum()); sm_tp += tp; sm_n += 1; sm_hit += int(tp > 0)
    return {"name": n, "fold": fold[n], "disease": disease[n], "dice": d, "gt": gr, "pred": prr,
            "err": abs(prr - gr) if prr is not None else 100.0,
            "band_gt": int((gs & band).sum()), "band_tp": int((gs & band & ps).sum()),
            "sm_gt": sm_gt, "sm_tp": sm_tp, "sm_n": sm_n, "sm_hit": sm_hit}


def agg(rows):
    ds = [r["dice"] for r in rows if r["dice"] is not None]
    return {"n": len(rows), "dice": round(float(np.mean(ds)), 4), "mae_pp": round(float(np.mean([r["err"] for r in rows])), 3),
            "band3_recall": round(sum(r["band_tp"] for r in rows) / max(1, sum(r["band_gt"] for r in rows)), 4),
            "small_px_recall": round(sum(r["sm_tp"] for r in rows) / max(1, sum(r["sm_gt"] for r in rows)), 4),
            "small_comp_hit": round(sum(r["sm_hit"] for r in rows) / max(1, sum(r["sm_n"] for r in rows)), 4),
            "mean_pred_minus_gt_pp": round(float(np.mean([(r["pred"] or 0) - r["gt"] for r in rows])), 2)}


names = sorted(fold)
rows = {"teacher_rule": [], "teacher_argmax": [], "c3": []}
for n in names:
    k = fold[n]
    rows["teacher_rule"].append(per_image(n, cv2.imread(str(R / f"fold{k}" / "oof" / "rule" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)))
    rows["teacher_argmax"].append(per_image(n, cv2.imread(str(R / f"fold{k}" / "oof" / "argmax" / f"{n}.png"), cv2.IMREAD_GRAYSCALE)))
    rows["c3"].append(per_image(n, c3(k, rgb_of(HERE / "data" / "real" / f"{n}_image.png"))))

out = {}
for key, rs in rows.items():
    o = agg(rs)
    o["per_fold"] = {k: agg([r for r in rs if r["fold"] == k]) for k in range(5)}
    o["per_disease"] = {d: agg([r for r in rs if r["disease"] == d]) for d in sorted(set(disease.values()))}
    out[key] = o

# 건강 devval 48장 과검: 겹마다 같은 48장을 판정하므로 겹별 수와 5겹 평균 확률 앙상블(가짜 라벨과 같은 방식은 아님) 대신 겹별 최댓값·합계를 낸다.
hp = sorted((HERE / "data" / "healthy_eval").glob("*.png"))
fp = {"teacher_rule": [], "teacher_argmax": [], "c3": []}
for k in range(5):
    cnt = {"teacher_rule": 0, "teacher_argmax": 0, "c3": 0}
    for p in hp:
        cnt["teacher_rule"] += int(ratio(cv2.imread(str(R / f"fold{k}" / "healthy_eval" / "rule" / p.name), cv2.IMREAD_GRAYSCALE)) > 1.0)
        cnt["teacher_argmax"] += int(ratio(cv2.imread(str(R / f"fold{k}" / "healthy_eval" / "argmax" / p.name), cv2.IMREAD_GRAYSCALE)) > 1.0)
        cnt["c3"] += int(ratio(c3(k, rgb_of(p))) > 1.0)
    for key in fp:
        fp[key].append(cnt[key])
for key in fp:
    out[key]["healthy_fp_over_1pct_by_fold"] = fp[key]
    out[key]["healthy_fp_worst_fold"] = f"{max(fp[key])}/48"

# 5/5 겹 비교와 부트스트랩 CI
rng = np.random.default_rng(20261211)
T, C = rows["teacher_rule"], rows["c3"]
idx_d = [i for i in range(len(names)) if T[i]["dice"] is not None and C[i]["dice"] is not None]
dd = np.array([T[i]["dice"] - C[i]["dice"] for i in idx_d])
de = np.array([T[i]["err"] - C[i]["err"] for i in range(len(names))])
bd = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(10000)]
be = [de[rng.integers(0, len(de), len(de))].mean() for _ in range(10000)]
out["compare_rule_vs_c3"] = {
    "folds_dice_better": sum(out["teacher_rule"]["per_fold"][k]["dice"] > out["c3"]["per_fold"][k]["dice"] for k in range(5)),
    "folds_mae_better": sum(out["teacher_rule"]["per_fold"][k]["mae_pp"] < out["c3"]["per_fold"][k]["mae_pp"] for k in range(5)),
    "dice_diff_mean": round(float(dd.mean()), 4), "dice_diff_ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    "mae_diff_mean": round(float(de.mean()), 3), "mae_diff_ci95": [round(float(np.percentile(be, 2.5)), 3), round(float(np.percentile(be, 97.5)), 3)],
}
out["thresholds"] = {k: json.loads((R / f"fold{k}" / "summary.json").read_text())["t_sel"] for k in range(5)}
(HERE / "eval3.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for key in rows:
    o = out[key]
    print(key, {k: v for k, v in o.items() if k not in ("per_fold", "per_disease")})
    print("   late", o["per_disease"]["Late_blight"], "\n   bact", o["per_disease"]["Bacterial_spot"])
print(out["compare_rule_vs_c3"], out["thresholds"])

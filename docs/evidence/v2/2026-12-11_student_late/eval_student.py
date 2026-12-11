# 2단계 학생 5겹 OOF 평가(학생 ONNX를 C3와 같은 전처리 predict_probs_work로). 1단계 eval3.py에서 고침.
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
T5 = Path("D:/LeafTrace_work/v2_teacher5")
VARIANTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["SA", "SB"]
fold = json.loads((T5 / "data" / "folds.json").read_text())
disease = {Path(r["image"]).stem: r["disease"].replace("Tomato___", "") for r in
           csv.DictReader(open(r"D:\LeafTrace_work\trackC\packages\cv_split.csv", encoding="utf-8"))}
MODELS = {"c3": [rf"D:\LeafTrace_work\trackC\out\C3_f{k}\leaftrace_unet_last.onnx" for k in range(5)]}
for v in VARIANTS:
    sub = f"SA_st_{v.lower()}_f" if v in ("LF", "LX") else f"{v}_st_f"
    MODELS[v] = [str(HERE / "out" / f"{sub}{k}" / "leaftrace_unet_last.onnx") for k in range(5)]
sess = {m: [ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in ps] for m, ps in MODELS.items()}


def run(m, k, rgb):
    _, p = predict_probs_work(sess[m][k], rgb, (256, 256))
    return p.argmax(0).astype(np.uint8)


def rgb_of(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


HERE_DATA = T5 / "data"


def ratio(m):
    return 100.0 * (m == 2).sum() / max(1, (m >= 1).sum())


def per_image(n, pr):
    gt = cv2.imread(str(HERE_DATA / "real" / f"{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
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
rows = {m: [] for m in MODELS}
for n in names:
    k = fold[n]
    rgb = rgb_of(HERE_DATA / "real" / f"{n}_image.png")
    for m in MODELS:
        rows[m].append(per_image(n, run(m, k, rgb)))

out = {}
for key, rs in rows.items():
    o = agg(rs)
    o["per_fold"] = {k: agg([r for r in rs if r["fold"] == k]) for k in range(5)}
    o["per_disease"] = {d: agg([r for r in rs if r["disease"] == d]) for d in sorted(set(disease.values()))}
    out[key] = o

# 건강 devval 48장 과검: 겹마다 같은 48장을 판정하므로 겹별 수와 5겹 평균 확률 앙상블(가짜 라벨과 같은 방식은 아님) 대신 겹별 최댓값·합계를 낸다.
hp = sorted((HERE_DATA / "healthy_eval").glob("*.png"))
hrgb = [rgb_of(p) for p in hp]
for m in MODELS:
    fp = [sum(int(ratio(run(m, k, x)) > 1.0) for x in hrgb) for k in range(5)]
    out[m]["healthy_fp_over_1pct_by_fold"] = fp
    out[m]["healthy_fp_worst_fold"] = f"{max(fp)}/48"

# 5/5 겹 비교와 부트스트랩 CI
C = rows["c3"]
for v in VARIANTS:
    rng = np.random.default_rng(20261211)
    T = rows[v]
    idx_d = [i for i in range(len(names)) if T[i]["dice"] is not None and C[i]["dice"] is not None]
    dd = np.array([T[i]["dice"] - C[i]["dice"] for i in idx_d])
    de = np.array([T[i]["err"] - C[i]["err"] for i in range(len(names))])
    bd = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(10000)]
    be = [de[rng.integers(0, len(de), len(de))].mean() for _ in range(10000)]
    out[f"compare_{v}_vs_c3"] = {
        "folds_dice_better": sum(out[v]["per_fold"][k]["dice"] > out["c3"]["per_fold"][k]["dice"] for k in range(5)),
        "folds_mae_better": sum(out[v]["per_fold"][k]["mae_pp"] < out["c3"]["per_fold"][k]["mae_pp"] for k in range(5)),
        "dice_diff_mean": round(float(dd.mean()), 4), "dice_diff_ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
        "mae_diff_mean": round(float(de.mean()), 3), "mae_diff_ci95": [round(float(np.percentile(be, 2.5)), 3), round(float(np.percentile(be, 97.5)), 3)],
    }
(HERE / f"eval_student_{'_'.join(VARIANTS)}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for key in rows:
    o = out[key]
    print(key, {k: v for k, v in o.items() if k not in ("per_fold", "per_disease")})
    print("   late", o["per_disease"]["Late_blight"], "\n   bact", o["per_disease"]["Bacterial_spot"])
for v in VARIANTS:
    print(v, out[f"compare_{v}_vs_c3"])

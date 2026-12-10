"""트랙 C-2 진단 (비용 $0). 입력: diag/probs/*.npz, real95 학습 마스크, 합성 학습 마스크.

devval 정답 마스크는 열지 않는다(건강 FP는 예측만으로 계산). DS-17 val·봉인 경로 없음.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(r"D:\LeafTrace_work\trackC")
NEW = Path(r"D:\LeafTrace_work\phase4_real95_nopvseg\package\leaftrace-train")
OLD = Path(r"D:\LeafTrace_work\phase4_real75_nopvseg\package\leaftrace-train")
P = HERE / "diag" / "probs"
FORBID = ("leaftrace_sealed", "test_manifest_pending_seal", "04_ds17_relabel", "ds17")


def safe(p):
    assert not any(t in str(p).lower() for t in FORBID), p
    return p


def rows(root):
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def mask012(path):
    a = np.asarray(Image.open(safe(path)).convert("L"), dtype=np.uint8)
    if set(np.unique(a).tolist()) <= {0, 1, 2}:
        return a
    o = np.zeros_like(a)
    o[a >= 64] = 1
    o[a >= 192] = 2
    return o


def short(d):
    return d.split("___")[1]


split = list(csv.DictReader(open(HERE / "packages" / "cv_split.csv", encoding="utf-8")))
info = {r["image"]: r for r in split}
new_rows = {r["image"]: r for r in rows(NEW)}
GT = {k: mask012(NEW / new_rows[k]["mask"]) for k in info}


def decide(pr, mode):
    """pr: (3,H,W). mode: ('argmax',) | ('les', t) 병반 임계 | ('leafles', tl, t)."""
    if mode[0] == "argmax":
        a = pr.argmax(0)
        return a >= 1, a == 2
    tl = mode[2] if len(mode) > 2 else None
    leaf = (pr[1] + pr[2]) >= (0.5 if tl is None else tl) if tl is not None else pr.argmax(0) >= 1
    les = leaf & (pr[2] >= mode[1])
    return leaf, les


def per_image(model, mode=("argmax",)):
    z = np.load(P / f"{model}.npz")
    out = []
    for k, pr in zip(z["real_keys"], z["real"]):
        pr = pr.astype(np.float32)
        g = GT[k]
        gl, gs = g >= 1, g == 2
        pl, ps = decide(pr, mode)
        gr = 100 * gs.sum() / gl.sum()
        pred_r = 100 * ps.sum() / pl.sum() if pl.sum() else 0.0
        les_only = 100 * ps.sum() / gl.sum()          # 분모를 정답 잎으로 고정 → 병반 마스크 오차만
        leaf_only = 100 * gs.sum() / max(1, pl.sum())  # 분자를 정답 병반으로 고정 → 잎(분모) 오차만
        tp = int((gs & ps).sum())
        d = 2 * tp / (gs.sum() + ps.sum()) if (gs.sum() + ps.sum()) else None
        out.append({
            "image": str(k), "fold": int(info[k]["fold"]), "disease": short(info[k]["disease"]),
            "gt_ratio": gr, "pred_ratio": pred_r, "err": pred_r - gr,
            "err_lesion_only": les_only - gr, "err_leaf_only": leaf_only - gr,
            "leaf_dice": 2 * (gl & pl).sum() / (gl.sum() + pl.sum()),
            "leaf_area_ratio": pl.sum() / gl.sum(),
            "les_area_ratio": ps.sum() / max(1, gs.sum()),
            "les_prec": tp / ps.sum() if ps.sum() else None, "les_rec": tp / gs.sum() if gs.sum() else None,
            "dice": d,
            # 병반 FP가 어디서 나오나: 정답 잎 위(병반 아님) vs 정답 배경
            "fp_on_leaf_px": int((ps & (g == 1)).sum()), "fp_on_bg_px": int((ps & (g == 0)).sum()),
            "fn_to_leaf_px": int((gs & pl & ~ps).sum()), "fn_to_bg_px": int((gs & ~pl).sum()),
            "gs_px": int(gs.sum()),
        })
    return out


def healthy_fp(model, mode=("argmax",)):
    z = np.load(P / f"{model}.npz")
    h = z["healthy"].astype(np.float32)  # (48, folds, 3, H, W)
    fps = []
    for f in range(h.shape[1]):
        n = 0
        for i in range(h.shape[0]):
            pl, ps = decide(h[i, f], mode)
            r = 100 * ps.sum() / pl.sum() if pl.sum() else 0.0
            n += int(r > 1.0)
        fps.append(n / h.shape[0])
    return fps


def summarize(pi):
    by = defaultdict(list)
    for x in pi:
        by[x["disease"]].append(x)
    by["ALL"] = pi
    res = {}
    for k, xs in by.items():
        e = np.array([x["err"] for x in xs])
        res[k] = {
            "n": len(xs), "gt_ratio_mean": round(float(np.mean([x["gt_ratio"] for x in xs])), 2),
            "mae": round(float(np.abs(e).mean()), 2), "bias": round(float(e.mean()), 2),
            "sd_err": round(float(e.std(ddof=1)), 2),
            "over_n": int((e > 5).sum()), "under_n": int((e < -5).sum()),
            "mae_lesion_only": round(float(np.mean([abs(x["err_lesion_only"]) for x in xs])), 2),
            "bias_lesion_only": round(float(np.mean([x["err_lesion_only"] for x in xs])), 2),
            "mae_leaf_only": round(float(np.mean([abs(x["err_leaf_only"]) for x in xs])), 2),
            "bias_leaf_only": round(float(np.mean([x["err_leaf_only"] for x in xs])), 2),
            "leaf_dice": round(float(np.mean([x["leaf_dice"] for x in xs])), 4),
            "leaf_area_ratio": round(float(np.median([x["leaf_area_ratio"] for x in xs])), 3),
            "les_area_ratio_median": round(float(np.median([x["les_area_ratio"] for x in xs])), 3),
            "les_prec": round(float(np.mean([x["les_prec"] for x in xs if x["les_prec"] is not None])), 3),
            "les_rec": round(float(np.mean([x["les_rec"] for x in xs if x["les_rec"] is not None])), 3),
            "dice": round(float(np.mean([x["dice"] for x in xs if x["dice"] is not None])), 4),
            "fp_on_leaf_share": round(sum(x["fp_on_leaf_px"] for x in xs) / max(1, sum(x["fp_on_leaf_px"] + x["fp_on_bg_px"] for x in xs)), 3),
            "fn_to_leaf_share": round(sum(x["fn_to_leaf_px"] for x in xs) / max(1, sum(x["fn_to_leaf_px"] + x["fn_to_bg_px"] for x in xs)), 3),
        }
    return res


def fold_mean(pi, key):
    v = defaultdict(list)
    for x in pi:
        if x[key] is not None:
            v[x["fold"]].append(abs(x[key]) if key == "err" else x[key])
    m = [np.mean(v[f]) for f in sorted(v)]
    return round(float(np.mean(m)), 4), round(float(np.std(m, ddof=1)), 4)


def nested_threshold(model, grid):
    """겹 f를 뺀 4겹 OOF로 병반 임계 t를 고르고(MAE 최소, Dice 손실 ≤ 0.01), 겹 f에 적용."""
    cache = {t: per_image(model, ("les", t)) for t in grid}
    base = per_image(model)
    folds = sorted({x["fold"] for x in base})
    chosen, held = [], []
    for f in folds:
        def score(t):
            xs = [x for x in cache[t] if x["fold"] != f]
            mae = np.mean([abs(x["err"]) for x in xs])
            d = np.mean([x["dice"] for x in xs if x["dice"] is not None])
            return mae, d
        bd = score(0.5)[1]
        cands = [(score(t)[0], t) for t in grid if score(t)[1] >= bd - 0.01]
        t = min(cands)[1]
        chosen.append(t)
        held += [x for x in cache[t] if x["fold"] == f]
    return chosen, held


def synth_vs_real():
    o = rows(OLD)
    syn = [r for r in o if r["split"] == "train" and r["source_type"] == "ds18_diseased"]
    real = [new_rows[k] for k in info]
    def stats(rs):
        by = defaultdict(list)
        cls = np.zeros(3)
        for r in rs:
            m = mask012((OLD if r in syn else NEW) / r["mask"])
            gl = (m >= 1).sum()
            if gl == 0:
                continue
            by[short(r["source_relpath"].split("/")[0])].append(100 * (m == 2).sum() / gl)
            cls += np.bincount(m.ravel(), minlength=3)[:3]
        return ({k: [len(v), round(float(np.mean(v)), 1), round(float(np.median(v)), 1)] for k, v in sorted(by.items())},
                [round(float(c / cls.sum()), 4) for c in cls])
    return {"synthetic_ds18_diseased": stats(syn), "real95": stats(real)}


def main():
    models = ["S1_last", "R0_best", "R0_last", "R1_last", "R2_best", "R2_last"]
    report = {}
    for m in models:
        pi = per_image(m)
        report[m] = {"summary": summarize(pi), "fold_dice": fold_mean(pi, "dice"), "fold_mae": fold_mean(pi, "err"),
                     "healthy_fp_by_fold": healthy_fp(m)}
        s = report[m]["summary"]
        print(f"== {m} dice {report[m]['fold_dice']} mae {report[m]['fold_mae']} fp {report[m]['healthy_fp_by_fold']}")
        for k in ["ALL", "Early_blight", "Late_blight", "Septoria_leaf_spot", "Bacterial_spot", "Target_Spot"]:
            x = s[k]
            print(f"  {k:20s} n{x['n']:3d} gt{x['gt_ratio_mean']:6.1f} mae{x['mae']:6.2f} bias{x['bias']:+6.2f} sd{x['sd_err']:6.2f} "
                  f"over{x['over_n']:3d} under{x['under_n']:3d} | lesOnly mae{x['mae_lesion_only']:6.2f} b{x['bias_lesion_only']:+6.2f} "
                  f"| leafOnly mae{x['mae_leaf_only']:5.2f} b{x['bias_leaf_only']:+5.2f} leafDice{x['leaf_dice']:.3f} "
                  f"| prec{x['les_prec']:.3f} rec{x['les_rec']:.3f} areaR{x['les_area_ratio_median']:.2f} fpOnLeaf{x['fp_on_leaf_share']:.2f} fnToLeaf{x['fn_to_leaf_share']:.2f}")
    grid = [round(t, 2) for t in np.arange(0.30, 0.86, 0.05)]
    report["threshold"] = {}
    for m in ["R0_best", "R0_last", "R1_last", "R2_best"]:
        chosen, held = nested_threshold(m, grid)
        fps = []
        z = np.load(P / f"{m}.npz")["healthy"].astype(np.float32)
        for f, t in enumerate(chosen):
            n = 0
            for i in range(z.shape[0]):
                pl, ps = decide(z[i, f], ("les", t))
                n += int((100 * ps.sum() / max(1, pl.sum())) > 1.0)
            fps.append(n / z.shape[0])
        report["threshold"][m] = {"chosen_t_by_fold": chosen, "dice": fold_mean(held, "dice"), "mae": fold_mean(held, "err"),
                                  "healthy_fp_by_fold": fps, "summary": {k: v for k, v in summarize(held).items() if k in ("ALL", "Early_blight", "Late_blight")}}
        r = report["threshold"][m]
        print(f"[nested t] {m} t={chosen} dice {r['dice']} mae {r['mae']} fp {fps} EB {r['summary']['Early_blight']['mae']}/{r['summary']['Early_blight']['bias']} LB {r['summary']['Late_blight']['mae']}/{r['summary']['Late_blight']['bias']}")
    # 오라클(겹 정보 무시, 상한 참고용): 사진마다 최적 임계 → 경계 오차 하한
    report["synth_vs_real"] = synth_vs_real()
    print(json.dumps(report["synth_vs_real"], ensure_ascii=False))
    (HERE / "diag" / "diag_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

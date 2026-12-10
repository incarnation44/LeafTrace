"""트랙 C OOF 평가: 겹별 ONNX를 그 겹 실사진(학습·선택에 안 쓰임)과 건강 devval 48장에 돌린다.

지표(사진별 → 겹 평균 → 겹 간 평균·표준편차)
- 병반 Dice, 면적비 절대오차(pp)
- 역병(Late_blight) 부분집합 Dice·오차
- 가장자리: 잎 경계 3 px 띠 병반 재현율(micro)
- 소반점: 정답 병반 연결 성분 중 64 px(256 기준 0.1%) 미만 성분의 화소 재현율(micro)과 성분 검출률
- 건강 FP: devval 건강 48장 중 병반 비율 > 1% 장수
DS-17 val·봉인 데이터 경로는 만들지 않는다(assert_safe_path).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\LeafTrace\src")
sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import leaf_boundary_band, load_mask_012, predict_probs_work  # noqa: E402
from leaftrace.paths import assert_safe_path  # noqa: E402

NEW = Path(r"D:\LeafTrace_work\phase4_real95_nopvseg\package\leaftrace-train")
OLD = Path(r"D:\LeafTrace_work\phase4_real75_nopvseg\package\leaftrace-train")
HERE = Path(r"D:\LeafTrace_work\trackC")
SMALL_PX = 64
RECIPES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["R0", "R1", "R2", "R3", "R4"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rows(root):
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return None if s == 0 else 2.0 * int((a & b).sum()) / s


def main():
    split = list(csv.DictReader(open(HERE / "packages" / "cv_split.csv", encoding="utf-8")))
    by_fold = {}
    for r in split:
        by_fold.setdefault(int(r["fold"]), []).append(r)
    healthy = [r for r in rows(OLD) if r["split"] == "devval" and r["source_type"] == "ds18_healthy"]
    assert len(healthy) == 48
    cache = {}

    def item(root, r):
        key = (str(root), r["image"])
        if key not in cache:
            img = root / r["image"]
            m = root / r["mask"]
            assert_safe_path(img)
            assert_safe_path(m)
            rgb = cv2.cvtColor(cv2.imread(str(img), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            # 건강 devval은 이미지만 쓴다(정답 마스크를 열지 않음)
            cache[key] = (rgb, load_mask_012(m) if root == NEW else None)
        return cache[key]

    new_rows = {r["image"]: r for r in rows(NEW)}
    results = {}
    for recipe in RECIPES:
        for ck in ("best", "last"):
            fold_stats = []
            per_image = []
            for f in sorted(by_fold):
                onnx = HERE / "out" / f"{recipe}_f{f}" / ("leaftrace_unet.onnx" if ck == "best" else "leaftrace_unet_last.onnx")
                if not onnx.is_file():
                    continue
                sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
                hw = tuple(int(v) for v in sess.get_inputs()[0].shape[2:4])
                ds, errs, lb_d, lb_e = [], [], [], []
                band_gt = band_tp = sm_gt = sm_tp = sm_comp = sm_hit = 0
                for s in by_fold[f]:
                    r = new_rows[s["image"]]
                    rgb, gt = item(NEW, r)
                    _, probs = predict_probs_work(sess, rgb, hw)
                    pred = np.argmax(probs, axis=0)
                    gl, gs = gt >= 1, gt == 2
                    pl, ps = pred >= 1, pred == 2
                    d = dice(gs, ps)
                    gr = 100.0 * gs.sum() / max(1, gl.sum())
                    pr = 100.0 * ps.sum() / pl.sum() if pl.sum() else None
                    e = abs(pr - gr) if pr is not None else 100.0
                    if d is not None:
                        ds.append(d)
                    errs.append(e)
                    late = s["disease"] == "Tomato___Late_blight"
                    if late:
                        if d is not None:
                            lb_d.append(d)
                        lb_e.append(e)
                    band = leaf_boundary_band(gl, 3)
                    band_gt += int((gs & band).sum())
                    band_tp += int((gs & band & ps).sum())
                    n, lab, st, _ = cv2.connectedComponentsWithStats(gs.astype(np.uint8), connectivity=8)
                    for c in range(1, n):
                        if st[c, cv2.CC_STAT_AREA] < SMALL_PX:
                            comp = lab == c
                            sm_gt += int(comp.sum())
                            tp = int((comp & ps).sum())
                            sm_tp += tp
                            sm_comp += 1
                            sm_hit += int(tp > 0)
                    per_image.append({"fold": f, "image": s["image"], "disease": s["disease"],
                                      "dice": None if d is None else round(d, 4), "gt_ratio": round(gr, 2),
                                      "pred_ratio": None if pr is None else round(pr, 2), "abs_err_pp": round(e, 2)})
                fp = 0
                for r in healthy:
                    rgb, _ = item(OLD, r)
                    _, probs = predict_probs_work(sess, rgb, hw)
                    pred = np.argmax(probs, axis=0)
                    lpx = int((pred >= 1).sum())
                    ratio = 100.0 * (pred == 2).sum() / lpx if lpx else 0.0
                    fp += int(ratio > 1.0)
                fold_stats.append({
                    "fold": f, "onnx_sha256": sha(onnx), "n": len(by_fold[f]),
                    "dice": float(np.mean(ds)), "mae": float(np.mean(errs)),
                    "late_dice": float(np.mean(lb_d)) if lb_d else None, "late_mae": float(np.mean(lb_e)) if lb_e else None,
                    "band3_recall": band_tp / band_gt if band_gt else None,
                    "small_px_recall": sm_tp / sm_gt if sm_gt else None,
                    "small_comp_hit": sm_hit / sm_comp if sm_comp else None,
                    "healthy_fp": fp, "healthy_n": len(healthy),
                })
            if not fold_stats:
                continue

            def ms(k):
                v = [x[k] for x in fold_stats if x[k] is not None]
                return [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4)]

            pooled_d = [p["dice"] for p in per_image if p["dice"] is not None]
            results[f"{recipe}_{ck}"] = {
                "folds": len(fold_stats), "dice": ms("dice"), "mae": ms("mae"), "late_dice": ms("late_dice"),
                "late_mae": ms("late_mae"), "band3_recall": ms("band3_recall"), "small_px_recall": ms("small_px_recall"),
                "small_comp_hit": ms("small_comp_hit"), "healthy_fp_rate": ms("healthy_fp"),
                "healthy_fp_max": max(x["healthy_fp"] for x in fold_stats),
                "pooled_dice_95": round(float(np.mean(pooled_d)), 4), "n_images": len(per_image),
                "per_fold": fold_stats, "per_image": per_image,
            }
            r = results[f"{recipe}_{ck}"]
            print(recipe, ck, "dice", r["dice"], "mae", r["mae"], "late", r["late_dice"], "band", r["band3_recall"],
                  "small", r["small_px_recall"], "fp_max", r["healthy_fp_max"], flush=True)
    # 건강 FP는 장수 → 비율로
    for r in results.values():
        r["healthy_fp_rate"] = [round(r["healthy_fp_rate"][0] / 48, 4), round(r["healthy_fp_rate"][1] / 48, 4)]
    out = HERE / (sys.argv[2] if len(sys.argv) > 2 else "oof_report.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, sha(out))


if __name__ == "__main__":
    main()

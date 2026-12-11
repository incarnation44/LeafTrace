# 역병 30장: 정답·교사(OOF argmax)·학생 SA·C3의 사진별 잎 면적, 병반 면적, 비율, 오차 분해.
import csv, json, sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, r"D:\LeafTrace\src"); sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import predict_probs_work  # noqa
T5 = Path("D:/LeafTrace_work/v2_teacher5"); ST = Path("D:/LeafTrace_work/v2_student")
fold = json.loads((T5 / "data/folds.json").read_text())
dis = {Path(r["image"]).stem: r["disease"].replace("Tomato___", "") for r in csv.DictReader(open(r"D:\LeafTrace_work\trackC\packages\cv_split.csv", encoding="utf-8"))}
names = sorted(n for n in fold if dis[n] == sys.argv[1]) if len(sys.argv) > 1 else sorted(n for n in fold if dis[n] == "Late_blight")
c3 = [ort.InferenceSession(rf"D:\LeafTrace_work\trackC\out\C3_f{k}\leaftrace_unet_last.onnx", providers=["CPUExecutionProvider"]) for k in range(5)]
sa = [ort.InferenceSession(str(ST / f"out/SA_st_f{k}/leaftrace_unet_last.onnx"), providers=["CPUExecutionProvider"]) for k in range(5)]
def stats(m, gt=None):
    leaf = int((m >= 1).sum()); les = int((m == 2).sum())
    d = {"leaf": leaf, "les": les, "ratio": round(100 * les / max(1, leaf), 2)}
    if gt is not None:
        gs, ps = gt == 2, m == 2
        d["dice"] = round(2 * int((gs & ps).sum()) / max(1, int(gs.sum() + ps.sum())), 3)
        d["fp_les"] = int((ps & ~gs).sum()); d["fn_les"] = int((gs & ~ps).sum())
        d["les_on_gt_bg"] = int((ps & (gt == 0)).sum())          # 정답 배경을 병반으로
        d["gt_les_pred_bg"] = int((gs & (m == 0)).sum())          # 정답 병반을 배경으로
        d["gt_les_pred_leaf"] = int((gs & (m == 1)).sum())
        d["leaf_iou"] = round(int(((gt >= 1) & (m >= 1)).sum()) / max(1, int(((gt >= 1) | (m >= 1)).sum())), 3)
    return d
rows = []
for n in names:
    k = fold[n]
    gt = cv2.imread(str(T5 / f"data/real/{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
    rgb = cv2.cvtColor(cv2.imread(str(T5 / f"data/real/{n}_image.png")), cv2.COLOR_BGR2RGB)
    te = cv2.imread(str(T5 / f"result/fold{k}/oof/argmax/{n}.png"), cv2.IMREAD_GRAYSCALE)
    r = {"name": n, "fold": k, "gt": stats(gt)}
    for key, m in (("teacher", te), ("sa", predict_probs_work(sa[k], rgb, (256, 256))[1].argmax(0).astype(np.uint8)),
                   ("c3", predict_probs_work(c3[k], rgb, (256, 256))[1].argmax(0).astype(np.uint8))):
        r[key] = stats(m, gt); r[key]["err"] = round(r[key]["ratio"] - r["gt"]["ratio"], 2)
        cv2.imwrite(str(Path("masks") / f"{n}_{key}.png"), m)
    rows.append(r)
Path("late_diag.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
print(f"{'name':28s} f  gt%   | teach err dice | SA err dice lIoU | C3 err dice | SA les_on_bg gtles->bg gtles->leaf")
for r in sorted(rows, key=lambda r: -abs(r["sa"]["err"])):
    print(f"{r['name'][:28]:28s} {r['fold']} {r['gt']['ratio']:5.1f} | {r['teacher']['err']:+6.1f} {r['teacher']['dice']:.2f} | {r['sa']['err']:+6.1f} {r['sa']['dice']:.2f} {r['sa']['leaf_iou']:.2f} | {r['c3']['err']:+6.1f} {r['c3']['dice']:.2f} | {r['sa']['les_on_gt_bg']:6d} {r['sa']['gt_les_pred_bg']:6d} {r['sa']['gt_les_pred_leaf']:6d}")
for key in ("teacher", "sa", "c3"):
    e = np.array([r[key]["err"] for r in rows])
    print(key, "MAE", round(abs(e).mean(), 2), "bias", round(e.mean(), 2), "over>5", int((e > 5).sum()), "under<-5", int((e < -5).sum()))

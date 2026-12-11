# 검수 원인 분석(GPU 없음): 교사 스모크 마스크와 C3(16c7e39e) 마스크를 같은 사진에서 비교한다.
# 잎 경계 기준은 PlantVillage segmented(배경 제거본)의 잎 실루엣이다. segmented는 일부 클래스에서 병반을 배경으로
# 잘라 낸 것이 알려져 있어(ADR-005/메모) 잎 IoU는 "참고"로만 쓴다.
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\LeafTrace\src")
sys.path.insert(0, r"D:\LeafTrace_work\edge_band_eval")
from eval_edge_band import predict_probs_work  # noqa: E402

HERE = Path(__file__).resolve().parent
COLOR = Path(r"D:\LeafTrace\data\raw\ds01_plantvillage\color")
SEG = Path(r"D:\LeafTrace\data\raw\ds01_plantvillage\segmented")
C3 = Path(r"D:\LeafTrace\web\dist\model\leaftrace_unet.onnx")
L = {"1": "ok", "2": "over", "3": "miss", "4": "edge", "5": "hard"}

rev = {r["name"]: r for r in csv.DictReader(open(HERE / "review_smoke_2026-12-10.csv", encoding="utf-8-sig")) if r["verdict"]}
inp = {p["name"]: p for p in json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))["pool"]}
sess = ort.InferenceSession(str(C3), providers=["CPUExecutionProvider"])
hw = tuple(int(v) for v in sess.get_inputs()[0].shape[2:4])


def seg_leaf(rel):
    stem = Path(rel).stem
    cands = list((SEG / Path(rel).parent).glob(stem + "*"))
    if not cands:
        return None
    im = cv2.imdecode(np.fromfile(str(cands[0]), np.uint8), cv2.IMREAD_COLOR)
    return im.max(axis=2) > 12  # 배경은 검정


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def border(m):
    return float(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean())


out = []
for name, r in rev.items():
    rel = inp[name]["relpath"]
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(str(COLOR / rel), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    t = cv2.imread(str(HERE / "result" / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    _, probs = predict_probs_work(sess, rgb, hw)
    c = probs.argmax(0).astype(np.uint8)
    if c.shape != t.shape:
        c = cv2.resize(c, t.shape[::-1], interpolation=cv2.INTER_NEAREST)
    sl = seg_leaf(rel)
    tl, cl = t >= 1, c >= 1
    n_t = cv2.connectedComponents(tl.astype(np.uint8))[0] - 1
    lab = r["class"].replace("Tomato___", "")
    rr = lambda m: 100.0 * (m == 2).sum() / max(1, (m >= 1).sum())
    out.append({
        "name": name, "class": lab, "verdict": L[r["verdict"]],
        "teacher_ratio": round(rr(t), 2), "c3_ratio": round(rr(c), 2),
        "leaf_iou_teacher_vs_seg": None if sl is None else round(iou(tl, sl), 4),
        "leaf_iou_c3_vs_seg": None if sl is None else round(iou(cl, sl), 4),
        "leaf_iou_teacher_vs_c3": round(iou(tl, cl), 4),
        "lesion_dice_teacher_vs_c3": round(2 * float(((t == 2) & (c == 2)).sum()) / max(1, int((t == 2).sum() + (c == 2).sum())), 4),
        "teacher_leaf_components": int(n_t), "teacher_leaf_border_frac": round(border(tl), 3),
        "teacher_leaf_frac": round(float(tl.mean()), 3), "seg_leaf_frac": None if sl is None else round(float(sl.mean()), 3),
    })

json.dump(out, open(HERE / "diag_review.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
med = lambda xs: round(float(np.median([x for x in xs if x is not None])), 3) if any(x is not None for x in xs) else None
print("by verdict")
for v in ["ok", "over", "miss", "edge", "hard"]:
    s = [o for o in out if o["verdict"] == v]
    print(f"{v:5s} n={len(s):3d} leafIoU T/seg {med([o['leaf_iou_teacher_vs_seg'] for o in s])} C3/seg {med([o['leaf_iou_c3_vs_seg'] for o in s])}"
          f" T/C3 {med([o['leaf_iou_teacher_vs_c3'] for o in s])} lesionDice T/C3 {med([o['lesion_dice_teacher_vs_c3'] for o in s])}"
          f" ratio T {med([o['teacher_ratio'] for o in s])} C3 {med([o['c3_ratio'] for o in s])} comps {med([o['teacher_leaf_components'] for o in s])}")
print("by class")
g = defaultdict(list)
for o in out:
    g[o["class"]].append(o)
for k, s in sorted(g.items()):
    print(f"{k[:22]:22s} n={len(s):3d} leafIoU T/seg {med([o['leaf_iou_teacher_vs_seg'] for o in s])} C3/seg {med([o['leaf_iou_c3_vs_seg'] for o in s])}"
          f" ratio T {med([o['teacher_ratio'] for o in s])} C3 {med([o['c3_ratio'] for o in s])} lesionDice T/C3 {med([o['lesion_dice_teacher_vs_c3'] for o in s])}")
print("all: leafIoU T/seg", med([o["leaf_iou_teacher_vs_seg"] for o in out]), "C3/seg", med([o["leaf_iou_c3_vs_seg"] for o in out]),
      "frac comps>1", round(np.mean([o["teacher_leaf_components"] > 1 for o in out]), 3))

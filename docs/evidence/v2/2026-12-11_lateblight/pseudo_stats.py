# 가짜 라벨: 클래스별 장수, 병반 비율 분포(5겹 평균 argmax), 겹 간 비율 표준편차, 노란(황화) 화소를 병반으로 칠한 비율.
import io, json, zipfile, collections
from pathlib import Path
import numpy as np
from PIL import Image
T5 = Path("D:/LeafTrace_work/v2_teacher5")
pool = {p["name"]: p["class"].replace("Tomato___", "") for p in json.loads((T5 / "inputs3.json").read_text(encoding="utf-8"))["pool"]}
zs = [zipfile.ZipFile(T5 / f"pseudo/fold{k}_pseudo.zip") for k in range(5)]
by = collections.defaultdict(list)
for n, cls in pool.items():
    ps = [np.asarray(Image.open(io.BytesIO(z.read(f"probs/{n}.png")))).astype(np.float32) / 255 for z in zs]
    rs = []
    for p in ps:
        m = p.argmax(2); rs.append(100 * (m == 2).sum() / max(1, (m >= 1).sum()))
    pm = np.mean(ps, 0); m = pm.argmax(2)
    rgb = np.asarray(Image.open(T5 / f"data/pool/{n}.jpg").convert("RGB")).astype(np.float32)
    hsv = np.asarray(Image.open(T5 / f"data/pool/{n}.jpg").convert("HSV")).astype(np.float32)
    yellow = (hsv[..., 0] > 25) & (hsv[..., 0] < 50) & (hsv[..., 1] > 90) & (m >= 1)   # PIL H 0~255: 노랑 대략 35~45
    unsure = ((pm[..., 2] > 0.3) & (pm[..., 2] < 0.7) & (m >= 1)).sum() / max(1, (m >= 1).sum())
    by[cls].append({"n": n, "ratio": float(np.mean(rs)), "ratio_ens": float(100 * (m == 2).sum() / max(1, (m >= 1).sum())),
                    "fold_std": float(np.std(rs)), "yellow_px": int(yellow.sum()), "yellow_as_les": int((yellow & (m == 2)).sum()),
                    "unsure_frac": float(unsure)})
out = {}
for cls, rs in sorted(by.items()):
    r = np.array([x["ratio_ens"] for x in rs]); s = np.array([x["fold_std"] for x in rs])
    yl = sum(x["yellow_as_les"] for x in rs) / max(1, sum(x["yellow_px"] for x in rs))
    out[cls] = {"n": len(rs), "ratio_mean": round(float(r.mean()), 1), "ratio_p50": round(float(np.median(r)), 1), "ratio_p90": round(float(np.percentile(r, 90)), 1),
                "fold_std_mean": round(float(s.mean()), 2), "fold_std_gt5": int((s > 5).sum()), "yellow_painted_as_lesion": round(yl, 3),
                "unsure_frac_mean": round(float(np.mean([x["unsure_frac"] for x in rs])), 3)}
    print(cls, out[cls])
Path("pseudo_stats.json").write_text(json.dumps({"summary": out, "per_image": by}, indent=1), encoding="utf-8")

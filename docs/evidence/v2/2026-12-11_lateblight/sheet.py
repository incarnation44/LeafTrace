import json, cv2, numpy as np
from pathlib import Path
T5 = Path("D:/LeafTrace_work/v2_teacher5")
rows = json.loads(Path("late_diag.json").read_text())
pick = sorted(rows, key=lambda r: -abs(r["sa"]["err"]))[:6]
def over(rgb, m):
    o = rgb.copy(); o[m == 2] = (0.45 * o[m == 2] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    c, _ = cv2.findContours((m >= 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, c, -1, (255, 255, 0), 1); return o
lines = []
for r in pick:
    n = r["name"]
    rgb = cv2.cvtColor(cv2.imread(str(T5 / f"data/real/{n}_image.png")), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(T5 / f"data/real/{n}_mask.png"), 0)
    tiles = [rgb, over(rgb, gt)] + [over(rgb, cv2.imread(f"masks/{n}_{k}.png", 0)) for k in ("teacher", "sa", "c3")]
    row = np.concatenate([cv2.resize(t, (256, 256), interpolation=cv2.INTER_NEAREST) for t in tiles], 1)
    hdr = np.full((22, row.shape[1], 3), 255, np.uint8)
    txt = f"{n} gt {r['gt']['ratio']:.1f}% | teacher {r['teacher']['err']:+.1f} | student {r['sa']['err']:+.1f} | C3 {r['c3']['err']:+.1f}   (photo, GT, teacher, student, C3)"
    cv2.putText(hdr, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    lines += [hdr, row]
cv2.imwrite("late_worst6.png", cv2.cvtColor(np.concatenate(lines, 0), cv2.COLOR_RGB2BGR))

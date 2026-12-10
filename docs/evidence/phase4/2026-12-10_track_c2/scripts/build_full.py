"""C3 최종 1단계 꾸러미: nopvseg(ca42ec61) 합성·건강·devval + real95 실사진 95장 전부.

교차검증 겹 꾸러미와 같은 구성에서 실사진만 95장 전부로 늘린 것. 누수 assert: train ∩ devval = ∅.
"""
import csv, hashlib, json, shutil, sys, zipfile
from pathlib import Path
sys.path.insert(0, r"D:\LeafTrace\src")
from leaftrace.paths import assert_safe_path

OLD = Path(r"D:\LeafTrace_work\phase4_real75_nopvseg\package\leaftrace-train")
NEW = Path(r"D:\LeafTrace_work\phase4_real95_nopvseg\package\leaftrace-train")
OUT = Path(r"D:\LeafTrace_work\trackC\packages_full")
OLD_SHA = "ca42ec6189c7dfe899f4d3c83586b84aac76dfb57a6d4f4faed2efe0e2fcca67"
NEW_SHA = "dabb96f46954cff4ca86c5871dab9fc6066ba7011ef8bad11c0ad9ac448a498f"
KEYS = ("source_sha256", "source_leaf_id", "source_group_id")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def load(root):
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as fp:
        r = csv.DictReader(fp); return r.fieldnames, list(r)

for p in (OLD, NEW, OUT): assert_safe_path(p)
assert sha(OLD / "manifest.csv") == OLD_SHA and sha(NEW / "manifest.csv") == NEW_SHA
cols, old = load(OLD); cols2, new = load(NEW); assert cols == cols2
devval = [r for r in old if r["split"] == "devval"]; assert len(devval) == 244
syn = [r for r in old if r["split"] == "train" and r["source_type"] != "ds16"]
real = sorted((r for r in new if r["split"] == "train" and r["source_type"] == "ds16"), key=lambda r: r["image"])
assert len(syn) == 1361 and len(real) == 95
train = [(r, OLD) for r in syn] + [(r, NEW) for r in real]
tk = {(k, r[k].strip()) for r, _ in train for k in KEYS if r[k].strip()}
dk = {(k, r[k].strip()) for r in devval for k in KEYS if r[k].strip()}
assert not (tk & dk), list(tk & dk)[:3]
rows = train + [(r, OLD) for r in devval]
names = [r["image"] for r, _ in rows]; assert len(names) == len(set(names))
if OUT.exists(): shutil.rmtree(OUT)
root = OUT / "s1_full" / "leaftrace-train"; (root / "images").mkdir(parents=True); (root / "masks").mkdir(parents=True)
for r, src in rows:
    for k in ("image", "mask"): shutil.copy2(src / r[k], root / r[k])
with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=cols); w.writeheader(); w.writerows([r for r, _ in rows])
for r in devval:
    for k in ("image", "mask"): assert sha(root / r[k]) == sha(OLD / r[k])
zp = OUT / "s1_full.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob("*")):
        if f.is_file(): z.write(f, f.relative_to(root.parent).as_posix())
s = {"name": "s1_full", "train": len(train), "train_real": len(real), "train_synthetic_healthy": len(syn),
     "devval": len(devval), "manifest_sha256": sha(root / "manifest.csv"), "zip_sha256": sha(zp),
     "leak_check": "train ∩ devval (source_sha256·leaf_id·group_id) = ∅"}
shutil.rmtree(OUT / "s1_full")
(OUT / "full_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
print(s)

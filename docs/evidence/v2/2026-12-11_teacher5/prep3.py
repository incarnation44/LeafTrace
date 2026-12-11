# 1단계 입력: 실사진 95장(5겹), 건강 학습 232장 + 임계값용 건강 40장(ds18_healthy train 272장을 고정 시드로 나눔),
# 건강 devval 48장(과검 측정 전용, 학습·임계값에 쓰지 않음), 가짜 라벨 대상 3,116장(QC 통과 후보).
import csv, hashlib, io, json, random, shutil, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
COLOR = Path("D:/LeafTrace/data/raw/ds01_plantvillage/color")
ZIP = Path("D:/LeafTrace_work/trackC/packages_full/s1_full.zip")
CV = Path("D:/LeafTrace_work/trackC/packages/cv_split.csv")
POOL = HERE / "pool_qc.csv"
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(POOL.read_bytes()) == "8dec6bb302b4ff7a7bfd165be0f477bba6b59a9ef15aebd2042e52607b18c635"
assert sha(ZIP.read_bytes()) == "13342f77ad1984232a5ba4a5020fe1869531126d14f145d38710a4dcf19dfb85"
assert sha(CV.read_bytes()) == "171a71df0f9f9993952790182c4b4e5da58507fb452950a5fb9e71bb11e7c22b"
out = HERE / "data"
if out.exists():
    shutil.rmtree(out)
for d in ("real", "healthy_train", "healthy_cal", "healthy_eval", "pool"):
    (out / d).mkdir(parents=True)
z = zipfile.ZipFile(ZIP)
man = list(csv.DictReader(io.StringIO(z.read("leaftrace-train/manifest.csv").decode("utf-8"))))
by_img = {r["image"]: r for r in man}
split = list(csv.DictReader(CV.open(encoding="utf-8")))
items = {"real": [], "healthy_train": [], "healthy_cal": [], "healthy_eval": [], "pool": []}
folds = {}
for s in split:
    r = by_img[s["image"]]; stem = Path(s["image"]).stem
    for kind in ("image", "mask"):
        (out / "real" / f"{stem}_{kind}.png").write_bytes(z.read("leaftrace-train/" + r[kind]))
    folds[stem] = int(s["fold"])
    items["real"].append({"name": stem, "fold": int(s["fold"]), "disease": s["disease"], "sha256": sha(z.read("leaftrace-train/" + r["image"]))})
(out / "folds.json").write_text(json.dumps(folds))
hl = sorted([r for r in man if r["split"] == "train" and r["source_type"] == "ds18_healthy"], key=lambda r: r["image"])
assert len(hl) == 272
rng = random.Random(20261211)
cal = set(r["image"] for r in rng.sample(hl, 40))
for r in hl:
    stem = Path(r["image"]).stem; d = "healthy_cal" if r["image"] in cal else "healthy_train"
    for kind in ("image", "mask"):
        (out / d / f"{stem}_{kind}.png").write_bytes(z.read("leaftrace-train/" + r[kind]))
    items[d].append({"name": stem, "sha256": sha(z.read("leaftrace-train/" + r["image"]))})
for r in man:
    if r["split"] == "devval" and r["source_type"] == "ds18_healthy":
        stem = Path(r["image"]).stem; b = z.read("leaftrace-train/" + r["image"])
        (out / "healthy_eval" / f"{stem}.png").write_bytes(b)
        items["healthy_eval"].append({"name": stem, "sha256": sha(b)})
train_src = {r["source_sha256"] for r in man}
seen = set()
for r in csv.DictReader(POOL.open(encoding="utf-8")):
    b = (COLOR / r["relpath"]).read_bytes()
    assert sha(b) == r["sha256"] and r["sha256"] not in train_src
    if r["sha256"] in seen:
        continue  # 후보 안의 완전 중복은 한 장만
    seen.add(r["sha256"])
    name = "p_" + r["sha256"][:16]
    (out / "pool" / f"{name}.jpg").write_bytes(b)
    items["pool"].append({"name": name, "class": r["class"], "relpath": r["relpath"], "sha256": r["sha256"]})
assert len({p["name"] for p in items["pool"]}) == len(items["pool"])
assert len(items["healthy_eval"]) == 48 and len(items["healthy_cal"]) == 40 and len(items["healthy_train"]) == 232
(HERE / "inputs3.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: len(v) for k, v in items.items()}, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) // 2**20, "MiB")

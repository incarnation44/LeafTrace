# 스모크 테스트 입력 준비: 실사진 95장(겹 0 검증), 건강 잎 76장(학습 음성), 가짜 라벨 후보 200장
# 모든 입력은 SHA-256을 적고, 후보 200장은 누수 검사 통과 풀(pool_clean.csv)에 있는지 assert 한다.
import csv, hashlib, io, json, random, shutil, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLOR = Path("D:/LeafTrace/data/raw/ds01_plantvillage/color")
ZIP = Path("D:/LeafTrace_work/trackC/packages_full/s1_full.zip")
CV = Path("D:/LeafTrace_work/trackC/packages/cv_split.csv")
POOL = HERE / "pool_clean.csv"
POOL_SHA = "60f99e6e633a586ec18315847f740c9e00f2fafa3cd4bc7f96d052cbecc95f64"
ZIP_SHA = "13342f77ad1984232a5ba4a5020fe1869531126d14f145d38710a4dcf19dfb85"
CV_SHA = "171a71df0f9f9993952790182c4b4e5da58507fb452950a5fb9e71bb11e7c22b"
SEED = 20261210


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


for p, want in ((POOL, POOL_SHA), (ZIP, ZIP_SHA), (CV, CV_SHA)):
    got = sha(p.read_bytes())
    assert got == want, f"{p} sha {got}"
for tok in ("leaftrace_sealed", "test_manifest_pending_seal", "04_ds17_relabel"):
    assert all(tok not in str(p).lower() for p in (COLOR, ZIP, CV, POOL))

out = HERE / "data"
if out.exists():
    shutil.rmtree(out)
(out / "real").mkdir(parents=True)
(out / "healthy").mkdir()
(out / "pool").mkdir()

split = list(csv.DictReader(CV.open(encoding="utf-8")))
assert len(split) == 95
z = zipfile.ZipFile(ZIP)
man = list(csv.DictReader(io.StringIO(z.read("leaftrace-train/manifest.csv").decode("utf-8"))))
by_img = {r["image"]: r for r in man}
items = {"real": [], "healthy": [], "pool": []}
for s in split:
    r = by_img[s["image"]]
    stem = Path(s["image"]).stem
    for kind in ("image", "mask"):
        b = z.read("leaftrace-train/" + r[kind])
        (out / "real" / f"{stem}_{kind}.png").write_bytes(b)
    items["real"].append({"name": stem, "fold": int(s["fold"]), "disease": s["disease"],
                          "image_sha256": sha(z.read("leaftrace-train/" + r["image"]))})

rng = random.Random(SEED)
hl = sorted([r for r in man if r["split"] == "train" and r["source_type"] == "ds18_healthy"], key=lambda r: r["image"])
for r in rng.sample(hl, 76):
    stem = Path(r["image"]).stem
    for kind in ("image", "mask"):
        (out / "healthy" / f"{stem}_{kind}.png").write_bytes(z.read("leaftrace-train/" + r[kind]))
    items["healthy"].append({"name": stem, "image_sha256": sha(z.read("leaftrace-train/" + r["image"]))})

pool = list(csv.DictReader(POOL.open(encoding="utf-8")))
pool_rel = {r["relpath"] for r in pool}
by_cls = {}
for r in pool:
    by_cls.setdefault(r["class"], []).append(r)
assert len(by_cls) == 10
for cls in sorted(by_cls):
    rows = sorted(by_cls[cls], key=lambda r: r["relpath"])
    for i, r in enumerate(rng.sample(rows, 20)):
        assert r["relpath"] in pool_rel
        b = (COLOR / r["relpath"]).read_bytes()
        assert sha(b) == r["sha256"], r["relpath"]
        name = f"{cls.replace('Tomato___', '')[:12].replace(' ', '_')}_{i:02d}"
        (out / "pool" / f"{name}.jpg").write_bytes(b)
        items["pool"].append({"name": name, "class": cls, "relpath": r["relpath"], "sha256": r["sha256"]})

assert len(items["pool"]) == 200 and len({p["sha256"] for p in items["pool"]}) == 200
(HERE / "inputs.json").write_text(json.dumps({"seed": SEED, "pool_csv_sha256": POOL_SHA, "train_zip_sha256": ZIP_SHA,
                                             "cv_split_sha256": CV_SHA, **items}, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: len(v) for k, v in items.items()}, sum(f.stat().st_size for f in out.rglob("*") if f.is_file()))

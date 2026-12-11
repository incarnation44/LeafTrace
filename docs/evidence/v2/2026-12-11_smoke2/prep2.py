# 2차 스모크 입력: 실사진 95장(겹 0 검증), 건강 학습 76장(1차와 같음), 건강 devval 48장(과검 확인용, 이미지만),
# A/B 비교 50장(QC 통과 후보 3,116장에서 클래스별 고정 시드 추출). 모든 입력 SHA-256 기록.
import csv, hashlib, io, json, random, shutil, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
COLOR = Path("D:/LeafTrace/data/raw/ds01_plantvillage/color")
ZIP = Path("D:/LeafTrace_work/trackC/packages_full/s1_full.zip")
POOL = HERE / "pool_qc.csv"
POOL_SHA = "8dec6bb302b4ff7a7bfd165be0f477bba6b59a9ef15aebd2042e52607b18c635"
SMOKE1 = Path("D:/LeafTrace_work/v2_smoke")
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(POOL.read_bytes()) == POOL_SHA
assert sha(ZIP.read_bytes()) == "13342f77ad1984232a5ba4a5020fe1869531126d14f145d38710a4dcf19dfb85"
out = HERE / "data"
if out.exists():
    shutil.rmtree(out)
shutil.copytree(SMOKE1 / "data" / "real", out / "real")
shutil.copytree(SMOKE1 / "data" / "healthy", out / "healthy")
shutil.copy(SMOKE1 / "data" / "folds.json", out / "folds.json")
(out / "healthy_eval").mkdir(); (out / "ab").mkdir()
z = zipfile.ZipFile(ZIP)
man = list(csv.DictReader(io.StringIO(z.read("leaftrace-train/manifest.csv").decode("utf-8"))))
hev = [r for r in man if r["split"] == "devval" and r["source_type"] == "ds18_healthy"]
assert len(hev) == 48
items = {"healthy_eval": [], "ab": []}
for r in hev:
    stem = Path(r["image"]).stem
    b = z.read("leaftrace-train/" + r["image"])
    (out / "healthy_eval" / f"{stem}.png").write_bytes(b)
    items["healthy_eval"].append({"name": stem, "sha256": sha(b)})
pool = list(csv.DictReader(POOL.open(encoding="utf-8")))
quota = {"Tomato___Bacterial_spot": 14, "Tomato___Septoria_leaf_spot": 10, "Tomato___Late_blight": 8,
         "Tomato___Early_blight": 6, "Tomato___Target_Spot": 6, "Tomato___healthy": 6}
rng = random.Random(20261211)
for cls, k in quota.items():
    rows = sorted([r for r in pool if r["class"] == cls], key=lambda r: r["relpath"])
    for i, r in enumerate(rng.sample(rows, k)):
        b = (COLOR / r["relpath"]).read_bytes()
        assert sha(b) == r["sha256"]
        name = f"{cls.replace('Tomato___', '')[:12]}_{i:02d}"
        (out / "ab" / f"{name}.jpg").write_bytes(b)
        items["ab"].append({"name": name, "class": cls, "relpath": r["relpath"], "sha256": r["sha256"]})
assert len(items["ab"]) == 50
(HERE / "inputs2.json").write_text(json.dumps({"pool_qc_sha256": POOL_SHA, "seed": 20261211, **items}, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: len(v) for k, v in items.items()})

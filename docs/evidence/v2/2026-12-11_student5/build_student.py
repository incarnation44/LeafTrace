"""v2 학생 꾸러미: C3 1단계 꾸러미(s1_f{k}) + 그 겹을 뺀 실사진 나머지 + 겹 k 교사의 가짜 라벨.

- 겹 k 학생은 겹 k 교사(겹 k 실사진을 보지 않은 교사)의 라벨만 쓴다.
- 실사진: s1_f{k}는 옛 75장 기준이라 59장뿐이다. s2_f{k}_h19의 ds16 train(real95에서 겹 k를 뺀 76장) 중 빠진 것을 더한다.
- 가짜 라벨: 교사 확률 PNG(배경·잎·병반 uint8)의 argmax. PlantVillage 건강 폴더 사진은 병반을 잎으로 바꾼다(건강 과검 억제).
- 최종(full): s1_full + 5겹 교사 확률 평균의 argmax.
- assert: 겹 k 검증 실사진 SHA-256이 꾸러미에 없음, 가짜 라벨 원본 SHA-256이 실사진·devval 원본과 겹치지 않음.
"""

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TC = Path("D:/LeafTrace_work/trackC")
T5 = Path("D:/LeafTrace_work/v2_teacher5")
OUT = HERE / "packages"
OUT.mkdir(exist_ok=True)
SUMMARY = json.loads((TC / "packages" / "cv_summary.json").read_text(encoding="utf-8"))
INPUTS = json.loads((T5 / "inputs3.json").read_text(encoding="utf-8"))
PSEUDO_SHA = dict(line.split(" *") [::-1] for line in (T5 / "pseudo.sha256").read_text().split("\n") if line.strip())
FULL_SHA = "13342f77ad1984232a5ba4a5020fe1869531126d14f145d38710a4dcf19dfb85"
COLS = ["split", "image", "mask", "full", "source_type", "source_relpath", "source_leaf_id", "source_group_id", "source_sha256"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fsha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def manifest(z: zipfile.ZipFile):
    return list(csv.DictReader(io.StringIO(z.read("leaftrace-train/manifest.csv").decode("utf-8-sig"))))


def png(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


pool_meta = {p["name"]: p for p in INPUTS["pool"]}
# 실사진 원본 SHA-256: s1_full 꾸러미 manifest의 source_sha256을 cv_split의 image로 찾는다.
_full_rows = {r["image"]: r for r in csv.DictReader(io.StringIO(zipfile.ZipFile(TC / "packages_full" / "s1_full.zip").read("leaftrace-train/manifest.csv").decode("utf-8-sig")))}
_cv = list(csv.DictReader((TC / "packages" / "cv_split.csv").open(encoding="utf-8")))
fold_of_sha = {_full_rows[r["image"]]["source_sha256"]: int(r["fold"]) for r in _cv}
assert len(fold_of_sha) == 95
real_sha_all = set(fold_of_sha) | {r["source_sha256"] for r in _full_rows.values() if r["source_type"] == "ds16"}


def pseudo_masks(probs_by_name):
    out = {}
    for name, p in probs_by_name.items():
        m = p.argmax(2).astype(np.uint8)
        if pool_meta[name]["class"].endswith("healthy"):
            m[m == 2] = 1
        out[name] = m
    return out


def read_probs(z: zipfile.ZipFile):
    return {Path(n).stem: np.asarray(Image.open(io.BytesIO(z.read(n)))).astype(np.float32)
            for n in z.namelist() if n.startswith("probs/")}


def build(name, base_zip, extra_real_rows, extra_real_zip, masks, val_sha):
    zin = zipfile.ZipFile(base_zip)
    rows = manifest(zin)
    dst = OUT / f"{name}.zip"
    zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED)
    for n in zin.namelist():
        if n != "leaftrace-train/manifest.csv":
            zout.writestr(n, zin.read(n))
    have = {r["source_sha256"] for r in rows}
    added_real = 0
    for r in extra_real_rows:
        if r["source_sha256"] in have:
            continue
        r = dict(r)
        stem = Path(r["image"]).stem + "_x"
        for kind in ("image", "mask"):
            data = extra_real_zip.read("leaftrace-train/" + r[kind])
            r[kind] = f"{kind}s/{stem}.png"
            zout.writestr("leaftrace-train/" + r[kind], data)
        rows.append(r)
        have.add(r["source_sha256"])
        added_real += 1
    lesion_frac = []
    for pname, m in sorted(masks.items()):
        meta = pool_meta[pname]
        assert meta["sha256"] not in real_sha_all
        img = (T5 / "data" / "pool" / f"{pname}.jpg").read_bytes()
        assert sha(img) == meta["sha256"]
        rgb = np.asarray(Image.open(io.BytesIO(img)).convert("RGB"))
        assert rgb.shape[:2] == m.shape == (256, 256)
        zout.writestr(f"leaftrace-train/images/{pname}.png", png(rgb))
        zout.writestr(f"leaftrace-train/masks/{pname}.png", png(m))
        rows.append({"split": "train", "image": f"images/{pname}.png", "mask": f"masks/{pname}.png", "full": "1",
                     "source_type": "v2_pseudo", "source_relpath": meta["relpath"], "source_leaf_id": "",
                     "source_group_id": "", "source_sha256": meta["sha256"]})
        lesion_frac.append(float((m == 2).sum()) / max(1, int((m >= 1).sum())))
    # 누수 assert
    srcs = [r["source_sha256"] for r in rows]
    assert not (set(srcs) & val_sha), "fold val photo inside package"
    n_real_train = sum(1 for r in rows if r["split"] == "train" and r["source_type"] == "ds16")
    assert n_real_train == 95 - len(val_sha), n_real_train
    dev_src = {r["source_sha256"] for r in rows if r["split"] == "devval"}
    pseudo_src = {r["source_sha256"] for r in rows if r["source_type"] == "v2_pseudo"}
    assert not (pseudo_src & dev_src)
    assert not (pseudo_src & {r["source_sha256"] for r in rows if r["source_type"] == "ds16"})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in COLS})
    mbytes = buf.getvalue().encode("utf-8")
    zout.writestr("leaftrace-train/manifest.csv", mbytes)
    zout.close()
    cnt = {}
    for r in rows:
        k = (r["split"], r["source_type"])
        cnt["/".join(k)] = cnt.get("/".join(k), 0) + 1
    info = {"name": name, "zip_sha256": fsha(dst), "manifest_sha256": sha(mbytes), "rows": len(rows),
            "added_real": added_real, "counts": cnt, "pseudo_lesion_frac_mean": round(float(np.mean(lesion_frac)), 4)}
    print(info, flush=True)
    return info


def main(which):
    infos = []
    for f in SUMMARY["folds"]:
        k = f["fold"]
        if which not in ("all", "folds", str(k)):
            continue
        s1 = TC / "packages" / f"s1_f{k}.zip"
        s2 = TC / "packages" / f"s2_f{k}_h19.zip"
        assert fsha(s1) == f["stage1"]["zip_sha256"] and fsha(s2) == f["stage2_h19"]["zip_sha256"]
        pz = T5 / "pseudo" / f"fold{k}_pseudo.zip"
        assert fsha(pz) == PSEUDO_SHA[f"pseudo/fold{k}_pseudo.zip"]
        z2 = zipfile.ZipFile(s2)
        extra = [r for r in manifest(z2) if r["split"] == "train" and r["source_type"] == "ds16"]
        val_sha = {s for s, fk in fold_of_sha.items() if fk == k}
        assert not ({r["source_sha256"] for r in extra} & val_sha)
        masks = pseudo_masks(read_probs(zipfile.ZipFile(pz)))
        infos.append(build(f"st_f{k}", s1, extra, z2, masks, val_sha))
    if which in ("all", "full"):
        full = TC / "packages_full" / "s1_full.zip"
        assert fsha(full) == FULL_SHA
        acc = None
        for k in range(5):
            pz = T5 / "pseudo" / f"fold{k}_pseudo.zip"
            assert fsha(pz) == PSEUDO_SHA[f"pseudo/fold{k}_pseudo.zip"]
            p = read_probs(zipfile.ZipFile(pz))
            acc = p if acc is None else {n: acc[n] + p[n] for n in acc}
        masks = pseudo_masks(acc)
        infos.append(build("st_full", full, [], None, masks, set()))
    (HERE / f"build_{which}.json").write_text(json.dumps(infos, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "folds")

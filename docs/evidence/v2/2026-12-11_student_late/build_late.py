"""역병 가짜 라벨 정리안 꾸러미: LF(교사 5겹 일치 424장만 남김), LX(역병 가짜 라벨 전부 제외).
LF 기준: 5겹 교사 병반 비율 표준편차 ≤ 2 pp 그리고 병반 확률 0.3~0.7 화소 비율 ≤ 0.08 (v2_lateblight/pseudo_stats.json).
라벨 자체는 build_student.py와 같다(겹 k 학생은 겹 k 교사 라벨, 최종은 5겹 평균). 이 스크립트는 고르는 사진만 바꾼다.
"""
import json
import sys
import zipfile
from pathlib import Path

import build_student as bs

HERE = Path(__file__).resolve().parent
ps = json.loads(Path("D:/LeafTrace_work/v2_lateblight/pseudo_stats.json").read_text(encoding="utf-8"))["per_image"]["Late_blight"]
late_all = {x["n"] for x in ps}
late_keep = {x["n"] for x in ps if x["fold_std"] <= 2 and x["unsure_frac"] <= 0.08}
assert len(late_all) == 792 and len(late_keep) == 424
DROP = {"lf": late_all - late_keep, "lx": late_all}


def main(tag, which):
    drop = DROP[tag]
    infos = []
    for f in bs.SUMMARY["folds"]:
        k = f["fold"]
        if which not in ("folds", str(k)):
            continue
        s1 = bs.TC / "packages" / f"s1_f{k}.zip"
        s2 = bs.TC / "packages" / f"s2_f{k}_h19.zip"
        assert bs.fsha(s1) == f["stage1"]["zip_sha256"] and bs.fsha(s2) == f["stage2_h19"]["zip_sha256"]
        pz = bs.T5 / "pseudo" / f"fold{k}_pseudo.zip"
        assert bs.fsha(pz) == bs.PSEUDO_SHA[f"pseudo/fold{k}_pseudo.zip"]
        z2 = zipfile.ZipFile(s2)
        extra = [r for r in bs.manifest(z2) if r["split"] == "train" and r["source_type"] == "ds16"]
        val_sha = {s for s, fk in bs.fold_of_sha.items() if fk == k}
        probs = {n: p for n, p in bs.read_probs(zipfile.ZipFile(pz)).items() if n not in drop}
        infos.append(bs.build(f"st_{tag}_f{k}", s1, extra, z2, bs.pseudo_masks(probs), val_sha))
    if which == "full":
        full = bs.TC / "packages_full" / "s1_full.zip"
        assert bs.fsha(full) == bs.FULL_SHA
        acc = None
        for k in range(5):
            pz = bs.T5 / "pseudo" / f"fold{k}_pseudo.zip"
            assert bs.fsha(pz) == bs.PSEUDO_SHA[f"pseudo/fold{k}_pseudo.zip"]
            p = {n: v for n, v in bs.read_probs(zipfile.ZipFile(pz)).items() if n not in drop}
            acc = p if acc is None else {n: acc[n] + p[n] for n in acc}
        infos.append(bs.build(f"st_{tag}_full", full, [], None, bs.pseudo_masks(acc), set()))
    (HERE / f"build_{tag}_{which}.json").write_text(json.dumps(infos, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

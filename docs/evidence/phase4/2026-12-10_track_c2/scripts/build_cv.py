"""트랙 C 5겹 교차검증 꾸러미 생성 (누수 0을 assert로 강제).

- 겹 대상: real95 꾸러미(dabb96f4…)의 ds16 train 95장
- 묶음: source_sha256 · source_leaf_id · source_group_id · D4 pHash(해밍 ≤ 10) 를 Union-Find로 묶어 같은 잎/연속 컷이 한 겹에만 들어가게
- 층화: 병해(폴더명)별로 묶음을 크기순으로 가장 작은 겹에 배정(시드 고정)
- 1단계 꾸러미: nopvseg(ca42ec61…) 전체에서 그 겹의 실사진만 뺌(합성·건강·devval 그대로)
- 2단계 꾸러미: real95에서 그 겹을 뺀 실사진 + 건강 잎 h19/h10(시드 20261127) + devval 244(ca42ec61과 바이트 동일)
- 봉인 데이터·DS-17 val·04_ds17_relabel 은 경로 자체를 만들지 않는다
"""
import csv
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\LeafTrace\src")
from leaftrace.paths import assert_safe_path  # noqa: E402

OLD = Path(r"D:\LeafTrace_work\phase4_real75_nopvseg\package\leaftrace-train")
NEW = Path(r"D:\LeafTrace_work\phase4_real95_nopvseg\package\leaftrace-train")
OUT = Path(r"D:\LeafTrace_work\trackC\packages")
OLD_SHA = "ca42ec6189c7dfe899f4d3c83586b84aac76dfb57a6d4f4faed2efe0e2fcca67"
NEW_SHA = "dabb96f46954cff4ca86c5871dab9fc6066ba7011ef8bad11c0ad9ac448a498f"
K = 5
SPLIT_SEED = 20261210
HEALTHY_SEED = 20261127
HEALTHY_NS = (19, 10)
PHASH_MAX = 10
KEYS = ("source_sha256", "source_leaf_id", "source_group_id")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(root: Path):
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as fp:
        r = csv.DictReader(fp)
        return r.fieldnames, list(r)


def phash_d4(path: Path) -> list[int]:
    """D4 8변환 DCT pHash(64비트)."""
    import cv2

    g = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    out = []
    for k in range(4):
        for flip in (False, True):
            a = np.rot90(g, k)
            a = a[:, ::-1] if flip else a
            d = cv2.dct(np.ascontiguousarray(a))[:8, :8].flatten()
            med = np.median(d[1:])
            out.append(int("".join("1" if v > med else "0" for v in d), 2))
    return out


def disease(r) -> str:
    return r["source_relpath"].split("/")[0]


def main() -> None:
    for p in (OLD, NEW, OUT):
        assert_safe_path(p)
    assert sha(OLD / "manifest.csv") == OLD_SHA and sha(NEW / "manifest.csv") == NEW_SHA
    cols, old = load(OLD)
    cols_new, new = load(NEW)
    assert cols == cols_new
    devval = [r for r in old if r["split"] == "devval"]
    assert len(devval) == 244
    old_train = [r for r in old if r["split"] == "train"]
    real = sorted((r for r in new if r["split"] == "train" and r["source_type"] == "ds16"), key=lambda r: r["image"])
    assert len(real) == 95
    old_real = {r["source_sha256"]: r for r in old_train if r["source_type"] == "ds16"}
    assert len(old_real) == 75
    for r in real:  # 기존 75장은 두 빌드에서 바이트가 같다
        o = old_real.get(r["source_sha256"])
        if o:
            assert sha(OLD / o["image"]) == sha(NEW / r["image"]) and sha(OLD / o["mask"]) == sha(NEW / r["mask"])

    # Union-Find 묶음
    parent = list(range(len(real)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for key in KEYS:
        seen = {}
        for i, r in enumerate(real):
            v = r[key].strip()
            if v:
                if v in seen:
                    union(i, seen[v])
                seen[v] = i
    hashes = [phash_d4(NEW / r["image"]) for r in real]
    near_pairs = 0
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            if min(bin(hashes[i][0] ^ h).count("1") for h in hashes[j]) <= PHASH_MAX:
                union(i, j)
                near_pairs += 1
    groups = defaultdict(list)
    for i in range(len(real)):
        groups[find(i)].append(i)
    # 한 묶음 안 병해가 섞이면 첫 병해로 층화(대부분 하나)
    by_dis = defaultdict(list)
    for g in groups.values():
        by_dis[disease(real[g[0]])].append(g)

    rng = random.Random(SPLIT_SEED)
    fold_of = {}
    load_n = [0] * K
    for dis in sorted(by_dis):
        gs = by_dis[dis]
        rng.shuffle(gs)
        gs.sort(key=len, reverse=True)
        per = [0] * K
        for g in gs:
            k = min(range(K), key=lambda f: (per[f], load_n[f], f))
            for i in g:
                fold_of[i] = k
            per[k] += len(g)
            load_n[k] += len(g)

    pool = sorted((r for r in old_train if r["source_type"] == "ds18_healthy"), key=lambda r: r["image"])
    assert len(pool) == 272
    picks = {n: sorted(random.Random(HEALTHY_SEED).sample(pool, n), key=lambda r: r["image"]) for n in HEALTHY_NS}

    def keyset(rows, extra_phash=None):
        s = {(k, r[k].strip()) for r in rows for k in KEYS if r[k].strip()}
        return s

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    split_rows = []
    summary = {"k": K, "split_seed": SPLIT_SEED, "phash_max": PHASH_MAX, "near_dup_pairs": near_pairs,
               "groups": len(groups), "old_manifest": OLD_SHA, "new_manifest": NEW_SHA, "folds": []}

    def write_pkg(name, rows_src):
        root = OUT / name / "leaftrace-train"
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir(parents=True)
        names = [r["image"] for r, _ in rows_src]
        assert len(names) == len(set(names)), name
        for r, src in rows_src:
            for k in ("image", "mask"):
                shutil.copy2(src / r[k], root / r[k])
        with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=cols)
            w.writeheader()
            w.writerows([r for r, _ in rows_src])
        for r, src in rows_src:
            if r["split"] == "devval":
                for k in ("image", "mask"):
                    assert sha(root / r[k]) == sha(OLD / r[k])
        msha = sha(root / "manifest.csv")
        zp = OUT / f"{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root.parent).as_posix())
        shutil.rmtree(OUT / name)
        return {"name": name, "manifest_sha256": msha, "zip_sha256": sha(zp),
                "zip_bytes": zp.stat().st_size, "rows": len(rows_src)}

    def sha_manifest(rows_src):
        import io
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\r\n")
        w.writeheader()
        w.writerows([r for r, _ in rows_src])
        return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()

    for k in range(K):
        val = [real[i] for i in range(len(real)) if fold_of[i] == k]
        val_idx = {i for i in range(len(real)) if fold_of[i] == k}
        val_sha = {r["source_sha256"] for r in val}
        val_keys = keyset(val)
        val_hash = [hashes[i] for i in val_idx]
        for r in val:
            split_rows.append({"fold": k, "image": r["image"], "disease": disease(r), **{c: r[c] for c in KEYS}})

        # 1단계: nopvseg 그대로에서 이 겹의 실사진만 뺌
        s1_train = [r for r in old_train if not (r["source_type"] == "ds16" and r["source_sha256"] in val_sha)]
        s1 = [(r, OLD) for r in s1_train] + [(r, OLD) for r in devval]
        # 2단계: 나머지 실사진 + 건강
        s2_real = [real[i] for i in range(len(real)) if fold_of[i] != k]

        # 누수 0 단언: 출처 키 + pHash
        def assert_disjoint(train_rows, label):
            inter = keyset(train_rows) & val_keys
            assert not inter, (label, k, list(inter)[:3])
            tr_real = [r for r in train_rows if r["source_type"] == "ds16"]
            for r in tr_real:
                j = real.index(next(x for x in real if x["source_sha256"] == r["source_sha256"]))
                for vh in val_hash:
                    d = min(bin(vh[0] ^ h).count("1") for h in hashes[j])
                    assert d > PHASH_MAX, (label, k, r["image"], d)

        assert_disjoint(s1_train, "stage1")
        assert not (keyset(devval) & val_keys), ("devval", k)
        fold_info = {"fold": k, "val_n": len(val), "val_by_disease": dict(Counter(disease(r) for r in val)),
                     "stage1_train_real": sum(r["source_type"] == "ds16" for r in s1_train)}
        fold_info["stage1"] = write_pkg(f"s1_f{k}", s1)
        for n in HEALTHY_NS:
            s2_train = s2_real + picks[n]
            assert_disjoint(s2_train, f"stage2_h{n}")
            s2 = [(r, NEW) for r in s2_real] + [(r, OLD) for r in picks[n]] + [(r, OLD) for r in devval]
            fold_info[f"stage2_h{n}"] = write_pkg(f"s2_f{k}_h{n}", s2)
        summary["folds"].append(fold_info)

    # 모든 실사진이 정확히 한 겹에
    assert sorted(fold_of) == list(range(95)) and sum(f["val_n"] for f in summary["folds"]) == 95
    with open(OUT / "cv_split.csv", "w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["fold", "image", "disease", *KEYS])
        w.writeheader()
        w.writerows(split_rows)
    summary["cv_split_sha256"] = sha(OUT / "cv_split.csv")
    summary["leak_check"] = ("각 겹: stage1/stage2 train ∩ 겹 검증 = ∅ (source_sha256·leaf_id·group_id·D4 pHash≤10), "
                             "devval ∩ 겹 = ∅")
    summary["healthy_picks"] = {n: [r["image"] for r in picks[n]] for n in HEALTHY_NS}
    (OUT / "cv_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "healthy_picks"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

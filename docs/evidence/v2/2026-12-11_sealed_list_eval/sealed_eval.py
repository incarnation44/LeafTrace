"""봉인 대기 목록(phase1/test_manifest_pending_seal) 단 1회 비교 평가: 학생 9f83663a vs C3 16c7e39e.

사용자 승인(2026-12-11): 병반 정답이 없으므로 병반 Dice는 하지 않고, 목록으로 평가할 수 있는 항목만 1회 잰다.
판정 기준은 실행 전에 이 머리말에 고정했다(src/leaftrace/constants.py KPI 재사용).

항목과 지표
  A. healthy_test_75: 건강 잎 과검 = status ok이고 병반 비율 > 1.0 %. KPI healthy_fp_max 0.05. Wilson 95% CI.
  B. healthy_test_75 + ds02_test_30: 잎 Dice(작업 해상도 잎 마스크 vs PlantVillage segmented 최댓값 > 10). KPI leaf_dice_min 0.90.
  C. perturb_test_300 × 15 교란(evalkit.perturb, 시드 고정): |비율(교란) − 비율(원본)| 중앙값·P95. KPI 2.0 / 5.0 pp.
     원본이나 교란본 중 하나라도 status가 ok가 아니면 실패로 세고, 차이 계산에서는 뺀다(실패 수는 따로 보고).
  D. ds20_ccmt_15(밭 사진, 정답 없음): status·QC·비율을 나란히 기록만 한다. 건강 5장의 과검 수는 참고.
심각한 퇴보(하나라도 해당하면 웹 전환 안 함)
  1) 학생 건강 과검률 > 5 % 이고 C3보다 높음, 또는 학생 과검 수가 C3보다 3장 이상 많음
  2) 학생 잎 Dice 평균 < 0.90, 또는 C3보다 0.02 넘게 낮음
  3) 교란 중앙값·P95가 KPI를 넘는데 C3는 KPI 안
  4) status 실패(ok 아님)가 C3보다 3건 이상 많음(항목 A·B·C 합계)
결과는 sealed_eval.json에 쓰고, 다시 돌리지 않는다(이미 있으면 멈춤).
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path("D:/LeafTrace")
sys.path.insert(0, str(REPO / "src"))
from leaftrace import constants as C  # noqa: E402
from leaftrace.core.int_area import resize_area_int, work_size  # noqa: E402
from leaftrace.evalkit.perturb import PERTURBATION_NAMES, apply_perturbation  # noqa: E402
from leaftrace.evalkit.stats import wilson_ci  # noqa: E402
from leaftrace.unet.ort_runner import UnetOnnxRunner, decode_unet_masks, preprocess_unet_rgb, softmax_logits  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "sealed_eval.json"
assert not OUT.exists(), "단 1회 평가: 결과가 이미 있다"
MAN = Path("D:/LeafTrace_work/phase1/test_manifest_pending_seal")
PV = REPO / "data/raw/ds01_plantvillage"
CCMT = REPO / "data/raw/ccmt_raw"
MODELS = {
    "student": ("D:/LeafTrace_work/v2_student/out/SA_st_lx_full/leaftrace_unet_last.onnx", "9f83663a10dc669bb33d825054b97c00b8692f7b32a3cb71f505191b62165262"),
    "c3": ("D:/LeafTrace_work/trackC/full_out/c3_full_s20261128/leaftrace_unet_last.onnx", "16c7e39e334a32762bac692ce207ed81237a872d9a76215d3a4be47c3ca05149"),
}
sha = lambda b: hashlib.sha256(b).hexdigest()
rows = {f: list(csv.DictReader((MAN / f"{f}.csv").open(encoding="utf-8-sig"))) for f in ("healthy_test_75", "ds02_test_30", "perturb_test_300", "ds20_ccmt_15")}
man_sha = {f: sha((MAN / f"{f}.csv").read_bytes()) for f in rows}


def load(path: Path, want_sha: str) -> np.ndarray:
    b = path.read_bytes()
    assert sha(b) == want_sha, path
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


runners = {}
for k, (p, s) in MODELS.items():
    assert sha(Path(p).read_bytes()) == s
    runners[k] = UnetOnnxRunner(p)


def measure(r: UnetOnnxRunner, src: np.ndarray):
    h0, w0 = src.shape[:2]
    tw, th = work_size(w0, h0, limit=C.WORK_LONG_SIDE_PX)
    work = resize_area_int(src, tw, th) if (tw, th) != (w0, h0) else src
    res, _t, _c = r._analyze_core(src, file_path="x.jpg", file_sha256="0" * 64)
    leaf = decode_unet_masks(softmax_logits(r._run_session(preprocess_unet_rgb(work, size=r.input_hw))), th, tw)[0]
    return res, leaf, (tw, th)


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


out = {"manifest_sha256": man_sha, "models": {k: v[1] for k, v in MODELS.items()}, "kpi": {k: C.KPI[k] for k in ("healthy_fp_max", "leaf_dice_min", "perturb_median_max_pp", "perturb_p95_max_pp")}}
per = {k: {"healthy": [], "leaf_dice": [], "perturb": [], "ccmt": [], "fail": 0} for k in MODELS}

# A + B
for f in ("healthy_test_75", "ds02_test_30"):
    for r in rows[f]:
        src = load(PV / "color" / r["relpath"], r["sha256"])
        segb = (PV / "segmented" / r["seg_relpath"]).read_bytes()
        assert sha(segb) == r["seg_sha256"]
        seg = cv2.cvtColor(cv2.imdecode(np.frombuffer(segb, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).max(axis=-1) > 10
        for k, run in runners.items():
            res, leaf, (tw, th) = measure(run, src)
            segw = cv2.resize(seg.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST).astype(bool) if seg.shape != (th, tw) else seg
            ok = res.status == "ok"
            per[k]["fail"] += int(not ok)
            per[k]["leaf_dice"].append({"set": f, "relpath": r["relpath"], "dice": round(dice(leaf, segw), 4), "status": res.status})
            if f == "healthy_test_75":
                per[k]["healthy"].append({"relpath": r["relpath"], "status": res.status, "ratio": res.ratio_pct, "qc": list(res.qc_flags or ()),
                                          "fp": bool(ok and res.ratio_pct is not None and res.ratio_pct > 1.0)})
    print("done", f, flush=True)

# C
for i, r in enumerate(rows["perturb_test_300"]):
    src = load(PV / "color" / r["relpath"], r["sha256"])
    imgs = [("orig", src)] + [(n, apply_perturbation(src, n)) for n in PERTURBATION_NAMES]
    for k, run in runners.items():
        base = None
        for n, im in imgs:
            res, _l, _w = measure(run, im)
            if n == "orig":
                base = res
                per[k]["fail"] += int(res.status != "ok")
                continue
            ok = res.status == "ok" and base.status == "ok"
            per[k]["fail"] += int(res.status != "ok")
            per[k]["perturb"].append({"relpath": r["relpath"], "class": r["class"], "p": n,
                                      "d": abs(res.ratio_pct - base.ratio_pct) if ok else None})
    if i % 50 == 49:
        print("perturb", i + 1, flush=True)

# D
for r in rows["ds20_ccmt_15"]:
    src = load(CCMT / r["relpath"], r["sha256"])
    for k, run in runners.items():
        res, _l, _w = measure(run, src)
        per[k]["ccmt"].append({"relpath": r["relpath"], "class": r["class"], "status": res.status, "ratio": res.ratio_pct, "qc": list(res.qc_flags or ())})

summ = {}
for k, p in per.items():
    hp = p["healthy"]
    fp = sum(x["fp"] for x in hp)
    rate, lo, hi = wilson_ci(fp, len(hp))
    ld = [x["dice"] for x in p["leaf_dice"]]
    pd = [x["d"] for x in p["perturb"] if x["d"] is not None]
    by_p = {n: round(float(np.median([x["d"] for x in p["perturb"] if x["p"] == n and x["d"] is not None])), 3) for n in PERTURBATION_NAMES}
    summ[k] = {
        "healthy_fp": fp, "healthy_n": len(hp), "healthy_fp_rate": round(rate, 4), "healthy_fp_ci95": [round(lo, 4), round(hi, 4)],
        "healthy_status_not_ok": sum(x["status"] != "ok" for x in hp),
        "leaf_dice_mean": round(float(np.mean(ld)), 4), "leaf_dice_min": round(float(np.min(ld)), 4),
        "leaf_dice_healthy": round(float(np.mean([x["dice"] for x in p["leaf_dice"] if x["set"] == "healthy_test_75"])), 4),
        "leaf_dice_ds02": round(float(np.mean([x["dice"] for x in p["leaf_dice"] if x["set"] == "ds02_test_30"])), 4),
        "perturb_n": len(pd), "perturb_median_pp": round(float(np.median(pd)), 3), "perturb_p95_pp": round(float(np.percentile(pd, 95)), 3),
        "perturb_median_by_type": by_p, "status_fail_total": p["fail"],
        "ccmt_status": {s: sum(x["status"] == s for x in p["ccmt"]) for s in sorted({x["status"] for x in p["ccmt"]})},
        "ccmt_healthy_ratio_gt1": sum(1 for x in p["ccmt"] if x["class"] == "healthy" and x["status"] == "ok" and (x["ratio"] or 0) > 1.0),
    }
s, c = summ["student"], summ["c3"]
reg = {
    "healthy_fp": (s["healthy_fp_rate"] > 0.05 and s["healthy_fp"] > c["healthy_fp"]) or (s["healthy_fp"] - c["healthy_fp"] >= 3),
    "leaf_dice": s["leaf_dice_mean"] < 0.90 or (c["leaf_dice_mean"] - s["leaf_dice_mean"] > 0.02),
    "perturb": (s["perturb_median_pp"] > 2.0 or s["perturb_p95_pp"] > 5.0) and (c["perturb_median_pp"] <= 2.0 and c["perturb_p95_pp"] <= 5.0),
    "status_fail": s["status_fail_total"] - c["status_fail_total"] >= 3,
}
out["summary"] = summ
out["severe_regression"] = reg
out["severe_regression_any"] = any(reg.values())
out["per_image"] = per
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"summary": summ, "severe_regression": reg}, indent=1, ensure_ascii=False))

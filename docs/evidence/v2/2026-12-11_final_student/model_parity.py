"""새 학생 ONNX로 Python 정본 · JS 후처리 · Rust(WASM) 후처리 3종 대조 (실사진).

1. Python: UnetOnnxRunner(실제 ORT 세션)로 작업 사진 → logits → 마스크·기록(32열).
2. 같은 작업 RGB + 같은 logits를 web/scripts/parity_cli.mjs에 넣는다.
   - unet_post: Rust lt_core.wasm의 lt_unet_post → 마스크 4종·32열 기록
   - record_csv: 같은 행 2개 → 0행은 JS 후처리, 1행은 Rust 코어로 32열 원본 CSV를 쓴다
3. 비교: Python vs Rust 마스크 화소 불일치 수, Python vs Rust 결정 열, JS vs Rust 원본 CSV 행 바이트.
사진: 실사진 95장 원본(PlantVillage JPEG). 봉인 세트·DS-17 val 경로는 쓰지 않는다.
사용: python model_parity.py <onnx> <lt_core.wasm> <작업 폴더>
"""

import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path("D:/LeafTrace")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))
from leaftrace import constants as C  # noqa: E402
from leaftrace.core.int_area import resize_area_int, work_size  # noqa: E402
from leaftrace.paths import assert_safe_path  # noqa: E402
from leaftrace.unet.ort_runner import (  # noqa: E402
    UnetOnnxRunner,
    decode_unet_masks,
    preprocess_unet_rgb,
    softmax_logits,
)

ONNX, WASM, WORK = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for p in (ONNX, WASM, WORK):
    assert_safe_path(p)
WORK.mkdir(parents=True, exist_ok=True)
COLOR = Path("D:/LeafTrace/data/raw/ds01_plantvillage/color")
TC = Path("D:/LeafTrace_work/trackC")
full = {r["image"]: r for r in csv.DictReader(io.StringIO(zipfile.ZipFile(TC / "packages_full/s1_full.zip").read("leaftrace-train/manifest.csv").decode("utf-8-sig")))}
cv = list(csv.DictReader((TC / "packages/cv_split.csv").open(encoding="utf-8")))
photos = [COLOR / full[r["image"]]["source_relpath"] for r in cv]
assert len(photos) == 95 and all(p.is_file() for p in photos)

sha = lambda b: hashlib.sha256(b).hexdigest()
model_sha = sha(ONNX.read_bytes())
runner = UnetOnnxRunner(ONNX)
cases, spec_cases, py = [], [], {}
for i, p in enumerate(photos):
    raw = p.read_bytes()
    fsha = sha(raw)
    src = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h0, w0 = src.shape[:2]
    tw, th = work_size(w0, h0, limit=C.WORK_LONG_SIDE_PX)
    work = resize_area_int(src, tw, th) if (tw, th) != (w0, h0) else src
    logits = runner._run_session(preprocess_unet_rgb(work, size=runner.input_hw)).astype(np.float32)
    result, _trip, _conf = runner._analyze_core(src, file_path="leaf.jpg", file_sha256=fsha)
    masks = decode_unet_masks(softmax_logits(logits), th, tw)[:4]
    cid = f"p{i:02d}"
    py[cid] = (result, masks, tw, th)
    np.ascontiguousarray(work).tofile(WORK / f"in_{cid}_input.bin")
    np.ascontiguousarray(logits[0]).tofile(WORK / f"in_{cid}_logits.bin")
    meta = {"file_path": "leaf.jpg", "file_sha256": fsha, "model_sha": model_sha, "result_id": "a" * 16,
            "run_id": "b" * 12, "ts_utc": "2026-12-11T00:00:00+00:00", "image_w": w0, "image_h": h0}
    base = {"input": f"in_{cid}_input.bin", "logits": f"in_{cid}_logits.bin"}
    spec_cases.append({"op": "unet_post", "id": cid, "args": {"in_h": 256, "in_w": 256, "w": tw, "h": th, "meta": meta}, **base})
    row = {"result_id": "a" * 16, "file_path": "leaf.jpg", "sample_id": "S", "leaf_id": "L", "condition": "default"}
    spec_cases.append({"op": "record_csv", "id": f"c{i:02d}", "args": {"in_h": 256, "in_w": 256, "w": tw, "h": th,
                       "run_id": "r" * 12, "rows": [row, row]}, **base})
(WORK / "spec.json").write_text(json.dumps({"wasm": str(WASM), "cases": spec_cases}), encoding="utf-8")
subprocess.run(["node", str(REPO / "web/scripts/parity_cli.mjs"), str(WORK)], check=True, timeout=1800)
res = json.loads((WORK / "out.json").read_text(encoding="utf-8"))

DET = ("status", "grade", "lesion_count", "leaf_px", "lesion_px", "ratio_pct", "ratio_lo", "ratio_hi", "qc_flags",
       "schema_version", "leaf_method", "lesion_method", "params_hash", "work_w", "work_h", "image_w", "image_h",
       "file_sha256", "model_sha", "disclaimer_code", "px_per_cm")
mask_total, mask_worst, col_diffs, js_rust_diff, js_rust_cols = 0, 0, {}, 0, {}
for i in range(len(photos)):
    cid = f"p{i:02d}"
    ref, masks, tw, th = py[cid]
    for j, key in enumerate(["leaf", "lo", "mid", "hi"]):
        m = np.fromfile(WORK / f"out_{cid}_{key}.bin", dtype=np.uint8).reshape(th, tw).astype(bool)
        n = int(np.sum(m != masks[j]))
        mask_total += n
        mask_worst = max(mask_worst, n)
    rec = res["cases"][cid]["record"]
    assert list(rec) == list(C.COLS)
    ref_rec = ref.to_record_dict()
    for k in DET:
        a, b = rec[k], ref_rec[k]
        same = (abs(a - b) <= 0.001) if isinstance(a, float) and isinstance(b, float) else (str(a) == str(b))
        if not same:
            col_diffs.setdefault(k, []).append(cid)
    rows = (WORK / f"out_c{i:02d}_raw.csv").read_bytes().split(b"\n")
    hdr, r_js, r_rs = rows[0], rows[1], rows[2]
    cols = hdr.decode().split(",")
    vj, vr = next(csv.reader([r_js.decode()])), next(csv.reader([r_rs.decode()]))
    assert len(cols) == len(vj) == len(vr) == 32
    for c, x, y in zip(cols, vj, vr):
        if x != y:
            js_rust_cols[c] = js_rust_cols.get(c, 0) + 1
    js_rust_diff += int(r_js != r_rs)
summary = {"onnx_sha256": model_sha, "wasm_sha256": sha(WASM.read_bytes()), "photos": len(photos),
           "python_vs_rust_mask_mismatch_px_total": mask_total, "python_vs_rust_mask_mismatch_px_worst": mask_worst,
           "python_vs_rust_record_col_diffs": col_diffs,
           "js_vs_rust_raw_csv_rows_differ": js_rust_diff, "js_vs_rust_differing_columns": js_rust_cols}
(WORK / "model_parity_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))

"""웹 데모 JS 파이프라인(web/src/pipeline.js)과 Python 기준 구현 대조.

Node가 없으면 건너뛴다. 모델 파일 없이 합성 입력·합성 logits로 계산 단계만 비교한다.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from leaftrace import constants as C
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.letterbox import border_fill, letterbox_box
from leaftrace.core.quantify import quantify_masks
from leaftrace.unet.ort_runner import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    UNET_INPUT_SIZE,
    decode_unet_masks,
    preprocess_unet_rgb,
    softmax_logits,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "web" / "scripts" / "parity_cli.mjs"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _smooth_logits(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """잎 모양 비슷한 매끈한 3클래스 logits(배경/잎/병반)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * rng.uniform(0.4, 0.6), w * rng.uniform(0.4, 0.6)
    r = np.hypot((yy - cy) / (0.35 * h), (xx - cx) / (0.3 * w))
    bg = 4.0 * (r - 1.0)
    leaf = 4.0 * (1.0 - r)
    lesion = np.full((h, w), -6.0, dtype=np.float32)
    for _ in range(int(rng.integers(2, 7))):
        ly, lx = rng.uniform(0.3, 0.7) * h, rng.uniform(0.3, 0.7) * w
        rad = rng.uniform(0.03, 0.12) * min(h, w)
        d = np.hypot(yy - ly, xx - lx) / rad
        lesion = np.maximum(lesion, 6.0 * (1.0 - d) + leaf * 0.5)
    noise = rng.normal(0.0, 0.3, size=(3, h, w)).astype(np.float32)
    logits = np.stack([bg, leaf, lesion]).astype(np.float32) + noise
    return logits[None, ...]


class _Run:
    def __init__(self, tmp: Path) -> None:
        self.dir = tmp
        self.cases: list[dict] = []

    def add(self, op: str, cid: str, *, args: dict, **files: np.ndarray) -> None:
        case: dict = {"op": op, "id": cid, "args": args}
        for key, arr in files.items():
            name = f"in_{cid}_{key}.bin"
            np.ascontiguousarray(arr).tofile(self.dir / name)
            case[key] = name
        self.cases.append(case)

    def run(self) -> dict:
        (self.dir / "spec.json").write_text(json.dumps({"cases": self.cases}), encoding="utf-8")
        assert NODE is not None
        subprocess.run([NODE, str(CLI), str(self.dir)], check=True, timeout=600)
        return json.loads((self.dir / "out.json").read_text(encoding="utf-8"))

    def out(self, cid: str, name: str, dtype: type) -> np.ndarray:
        return np.fromfile(self.dir / f"out_{cid}_{name}.bin", dtype=dtype)


def _quant_dict(q) -> dict:
    return {
        "status": q.status,
        "leaf_px": q.leaf_px,
        "lesion_px": q.lesion_px,
        "ratio_pct": q.ratio_pct,
        "ratio_lo": q.ratio_lo,
        "ratio_hi": q.ratio_hi,
        "lesion_count": q.lesion_count,
        "grade": q.grade,
        "grade_ambig": q.grade_ambig,
    }


def test_web_pipeline_matches_python(tmp_path: Path) -> None:
    rng = np.random.default_rng(C.SEED)
    run = _Run(tmp_path)

    dims = [(4000, 3000), (3000, 4000), (1024, 1024), (1025, 77), (8192, 64), (640, 480), (1023, 1025)]
    dims += [(int(w), int(h)) for w, h in rng.integers(64, 8193, size=(40, 2))]
    run.add("work_size", "ws", args={"dims": dims})

    lb_dims = [(300, 400, 256, 256), (400, 300, 256, 256), (768, 1024, 256, 256), (1024, 683, 256, 256),
               (77, 1025, 256, 256), (256, 256, 256, 256), (500, 333, 384, 256), (99, 101, 32, 64)]
    lb_dims += [(int(h), int(w), 256, 256) for h, w in rng.integers(1, 3000, size=(40, 2))]
    run.add("letterbox", "lb", args={"dims": lb_dims})
    bf_imgs = {}
    for i, (bh, bw) in enumerate([(2, 9), (3, 3), (40, 17), (300, 400)]):
        img = rng.integers(0, 256, size=(bh, bw, 3), dtype=np.uint8)
        bf_imgs[i] = img
        run.add("border_fill", f"bf{i}", args={"w": bw, "h": bh}, input=img)

    values = [0.0078125, 2.0**-7 * 3, 12.3456785, 100.0, 1 / 3, 33.3333335, 0.0000005]
    values += [float(100.0 * a / b) for a, b in rng.integers(1, 100000, size=(200, 2)) if a <= b]
    run.add("round6", "r6", args={"values": values})

    area_cases = [((97, 131), (33, 64)), ((640, 480), (256, 256)), ((1500, 999), (1024, 682)),
                  ((300, 300), (299, 1)), ((257, 256), (256, 256))]
    imgs = {}
    for i, ((sw, sh), (tw, th)) in enumerate(area_cases):
        img = rng.integers(0, 256, size=(sh, sw, 3), dtype=np.uint8)
        imgs[i] = (img, tw, th)
        run.add("resize_area_int", f"ra{i}", args={"src_w": sw, "src_h": sh, "w": tw, "h": th}, input=img)

    pre_cases = [(512, 384), (256, 256), (1024, 768), (200, 150), (300, 120), (300, 400), (683, 1024), (180, 320)]
    pre_imgs = {}
    for i, (sw, sh) in enumerate(pre_cases):
        img = rng.integers(0, 256, size=(sh, sw, 3), dtype=np.uint8)
        pre_imgs[i] = img
        run.add("preprocess", f"pp{i}", args={"src_w": sw, "src_h": sh, "out_h": 256, "out_w": 256}, input=img)

    logit_sets = {i: _smooth_logits(rng, 256, 256) for i in range(4)}
    for i, lg in logit_sets.items():
        run.add("softmax", f"sm{i}", args={"h": 256, "w": 256}, input=lg[0])

    dec_cases = [(1024, 768), (256, 256), (683, 1024), (200, 150), (300, 400), (1024, 77)]
    dec_probs = {}
    for i, (ow, oh) in enumerate(dec_cases):
        p = softmax_logits(logit_sets[i % 4])
        dec_probs[i] = (p, ow, oh)
        run.add("decode", f"dc{i}", args={"in_h": 256, "in_w": 256, "out_h": oh, "out_w": ow}, input=p)

    quant_cases = {}
    for i in range(6):
        h, w = int(rng.integers(20, 300)), int(rng.integers(20, 300))
        leaf = rng.random((h, w)) < (0.005 if i == 0 else 0.7)
        hi = rng.random((h, w)) < 0.3
        mid = hi & (rng.random((h, w)) < 0.6)
        lo = mid & (rng.random((h, w)) < 0.5)
        quant_cases[i] = (leaf, lo, mid, hi)
        stacked = np.stack([leaf, lo, mid, hi]).astype(np.uint8)
        run.add("quantify", f"qt{i}", args={"w": w, "h": h}, input=stacked)

    pipe_cases = [(3024, 4032), (1600, 1200), (800, 600)]
    pipe = {}
    for i, (sw, sh) in enumerate(pipe_cases):
        base = cv2.resize(rng.integers(0, 256, size=(sh // 16, sw // 16, 3), dtype=np.uint8), (sw, sh))
        lg = _smooth_logits(rng, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
        pipe[i] = (base, lg)
        run.add("pipeline", f"pl{i}", args={"src_w": sw, "src_h": sh, "in_h": 256, "in_w": 256},
                input=base, logits=lg[0])

    res = run.run()

    k = res["constants"]
    assert k["WORK_LONG_SIDE_PX"] == C.WORK_LONG_SIDE_PX
    assert k["MIN_SHORT_SIDE_PX"] == C.MIN_SHORT_SIDE_PX
    assert k["MAX_LONG_SIDE_PX"] == C.MAX_LONG_SIDE_PX
    assert k["MIN_LEAF_AREA_RATIO"] == C.MIN_LEAF_AREA_RATIO
    assert tuple(k["GRADE_EDGES"]) == C.GRADE_EDGES
    assert tuple(k["GRADE_LABELS"]) == C.GRADE_LABELS
    assert k["UNET_INPUT_SIZE"] == UNET_INPUT_SIZE
    assert tuple(k["IMAGENET_MEAN"]) == IMAGENET_MEAN
    assert tuple(k["IMAGENET_STD"]) == IMAGENET_STD

    assert [tuple(v) for v in res["cases"]["lb"]] == [tuple(letterbox_box(*d))[:4] for d in lb_dims]
    for i, img in bf_imgs.items():
        assert tuple(res["cases"][f"bf{i}"]) == border_fill(img)

    assert [tuple(v) for v in res["cases"]["ws"]] == [work_size(w, h) for w, h in dims]
    assert res["cases"]["r6"] == [round(v, 6) for v in values]

    for i, (img, tw, th) in imgs.items():
        got = run.out(f"ra{i}", "rgb", np.uint8).reshape(th, tw, 3)
        np.testing.assert_array_equal(got, resize_area_int(img, tw, th))

    for i, img in pre_imgs.items():
        got = run.out(f"pp{i}", "x", np.float32).reshape(1, 3, 256, 256)
        ref = preprocess_unet_rgb(img, 256)
        sh, sw = img.shape[:2]
        lb = letterbox_box(sh, sw, 256, 256)
        if lb.pad_w >= 256 and lb.pad_h >= 256:
            np.testing.assert_array_equal(got, ref)  # 축소 경로는 비트 단위 일치
        else:
            # 확대(cv2 쌍선형) 경로: 화소값 ±1 이내
            step = max(1.0 / 255.0 / s for s in IMAGENET_STD) + 1e-6
            assert float(np.max(np.abs(got - ref))) <= step

    for i, lg in logit_sets.items():
        got = run.out(f"sm{i}", "p", np.float32).reshape(3, 256, 256)
        np.testing.assert_allclose(got, softmax_logits(lg), rtol=0, atol=5e-7)  # exp 구현 차이 1~2 ulp

    for i, (p, ow, oh) in dec_probs.items():
        ref = decode_unet_masks(p, oh, ow)
        for j, key in enumerate(["leaf", "lo", "mid", "hi"]):
            got = run.out(f"dc{i}", key, np.uint8).reshape(oh, ow).astype(bool)
            mismatch = int(np.sum(got != ref[j]))
            assert mismatch <= max(2, (ow * oh) // 100000), (i, key, mismatch)
        conf = run.out(f"dc{i}", "confidence", np.float32).reshape(oh, ow)
        np.testing.assert_allclose(conf, ref[4], rtol=0, atol=1e-5)  # cv2 float 보간과 ulp 수준 차이

    for i, (leaf, lo, mid, hi) in quant_cases.items():
        assert res["cases"][f"qt{i}"] == _quant_dict(quantify_masks(leaf, lo, mid, hi))

    for i, (base, lg) in pipe.items():
        sh, sw = base.shape[:2]
        tw, th = work_size(sw, sh)
        work = resize_area_int(base, tw, th)
        x = run.out(f"pl{i}", "x", np.float32).reshape(1, 3, 256, 256)
        np.testing.assert_array_equal(x, preprocess_unet_rgb(work, 256))
        leaf, lo, mid, hi, _ = decode_unet_masks(softmax_logits(lg), th, tw)
        ref = _quant_dict(quantify_masks(leaf, lo, mid, hi))
        got = res["cases"][f"pl{i}"]
        assert got["work"] == [tw, th]
        assert got["status"] == ref["status"] == "ok"
        assert abs(got["ratio_pct"] - ref["ratio_pct"]) <= 0.001
        assert abs(got["leaf_px"] - ref["leaf_px"]) <= 2
        assert got["lesion_count"] == ref["lesion_count"]
        assert got["grade"] == ref["grade"]


# ── Rust lt_unet_post(웹 U-Net 후처리)와 32열 CSV 대조 ─────────────────────────────

_WASM_DEFAULT = REPO_ROOT / "rust" / "target" / "wasm32-unknown-unknown" / "release" / "lt_core.wasm"


def _core_wasm() -> Path | None:
    raw = os.environ.get("LT_CORE_WASM")
    path = Path(raw) if raw else _WASM_DEFAULT
    return path if path.is_file() else None


class _FakeSession:
    """UnetOnnxRunner에 꽂는 가짜 세션: 미리 정한 logits를 돌려준다."""

    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits

    def run(self, _names, _feeds):
        return [self.logits]


def _leafy_rgb(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """종이 배경 위 초록 타원 잎과 갈색 점(QC 계산이 의미 있게 나오는 합성 작업 사진)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((yy - h / 2) / (0.35 * h), (xx - w / 2) / (0.3 * w))
    img = np.empty((h, w, 3), dtype=np.float32)
    img[...] = (225.0, 222.0, 214.0)
    leaf = r <= 1.0
    img[leaf] = (70.0, 135.0, 55.0)
    for _ in range(4):
        ly, lx = rng.uniform(0.35, 0.65) * h, rng.uniform(0.35, 0.65) * w
        spot = np.hypot(yy - ly, xx - lx) <= rng.uniform(0.02, 0.06) * min(h, w)
        img[spot & leaf] = (120.0, 85.0, 40.0)
    img += rng.normal(0.0, 6.0, size=img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _two_leaf_logits(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.minimum(
        np.hypot((yy - h / 2) / (0.3 * h), (xx - w / 4) / (0.18 * w)),
        np.hypot((yy - h / 2) / (0.3 * h), (xx - 3 * w / 4) / (0.18 * w)),
    )
    bg, leaf = 4.0 * (r - 1.0), 4.0 * (1.0 - r)
    lesion = np.full((h, w), -6.0, dtype=np.float32)
    return np.stack([bg, leaf, lesion]).astype(np.float32)[None, ...]


def _python_unet(rgb: np.ndarray, logits: np.ndarray, file_sha: str):
    from leaftrace.unet.ort_runner import UnetOnnxRunner

    runner = UnetOnnxRunner("model.onnx", session=_FakeSession(logits), model_sha="e" * 64)
    result, _triplet, _conf = runner._analyze_core(rgb, file_path="leaf.jpg", file_sha256=file_sha)
    leaf, lo, mid, hi, _ = decode_unet_masks(softmax_logits(logits), rgb.shape[0], rgb.shape[1])
    return result, (leaf, lo, mid, hi)


def test_web_record_constants_match_python(tmp_path: Path) -> None:
    from leaftrace.core.pipeline import load_profile

    res = _Run(tmp_path).run()
    prof = load_profile()
    assert tuple(res["constants"]["COLS"]) == C.COLS
    assert res["constants"]["PARAMS_HASH"] == prof.params_hash
    assert res["constants"]["PROFILE_VERSION"] == prof.version


@pytest.mark.skipif(_core_wasm() is None, reason="lt_core.wasm not built (cargo build --target wasm32-unknown-unknown)")
def test_unet_post_matches_python(tmp_path: Path) -> None:
    import cv2 as _cv2

    from leaftrace.record.schema import validate_record

    rng = np.random.default_rng(C.SEED + 7)
    run = _Run(tmp_path)
    wasm = _core_wasm()
    assert wasm is not None

    base = _leafy_rgb(rng, 1024, 768)
    cases: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "normal": (base, _smooth_logits(rng, 256, 256)),
        "portrait": (_leafy_rgb(rng, 683, 1024), _smooth_logits(rng, 256, 256)),
        "blur": (_cv2.GaussianBlur(base, (0, 0), 9), _smooth_logits(rng, 256, 256)),
        "bright": (np.clip(base.astype(np.int16) + 140, 0, 255).astype(np.uint8), _smooth_logits(rng, 256, 256)),
        "border": (base, (_smooth_logits(rng, 256, 256) * np.float32(0.25) + np.array([-3, 3, 0], np.float32)[None, :, None, None]).astype(np.float32)),
        "two_leaves": (base, _two_leaf_logits(256, 256)),
        "no_leaf": (base, np.stack([np.full((256, 256), 9.0), np.full((256, 256), -9.0), np.full((256, 256), -9.0)]).astype(np.float32)[None, ...]),
        "identity": (_leafy_rgb(rng, 256, 256), _smooth_logits(rng, 256, 256)),
        "gray": (np.clip(rng.normal(128.0, 25.0, size=(600, 800, 1)).repeat(3, axis=2), 0, 255).astype(np.uint8),
                 _smooth_logits(rng, 256, 256)),
    }
    file_sha = "f" * 64
    for cid, (rgb, lg) in cases.items():
        h, w = rgb.shape[:2]
        meta = {"file_path": "leaf.jpg", "file_sha256": file_sha, "model_sha": "e" * 64, "result_id": "a" * 16,
                "run_id": "b" * 12, "ts_utc": "2026-12-09T00:00:00+00:00", "image_w": w, "image_h": h}
        run.add("unet_post", cid, args={"in_h": 256, "in_w": 256, "w": w, "h": h, "meta": meta},
                input=rgb, logits=lg[0])
    spec_cases = run.cases
    (tmp_path / "spec.json").write_text(json.dumps({"wasm": str(wasm), "cases": spec_cases}), encoding="utf-8")
    assert NODE is not None
    subprocess.run([NODE, str(CLI), str(tmp_path)], check=True, timeout=600)
    res = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))

    seen_flags: set[str] = set()
    worst = 0
    for cid, (rgb, lg) in cases.items():
        h, w = rgb.shape[:2]
        ref, ref_masks = _python_unet(rgb, lg, file_sha)
        got = res["cases"][cid]
        rec = got["record"]
        validate_record(rec)
        assert list(rec) == list(C.COLS)

        # 마스크: cv2 float 보간과 ulp 차이로 경계 몇 화소만 다를 수 있다(decode 대조와 같은 한도)
        for j, key in enumerate(["leaf", "lo", "mid", "hi"]):
            m = run.out(cid, key, np.uint8).reshape(h, w).astype(bool)
            mismatch = int(np.sum(m != ref_masks[j]))
            worst = max(worst, mismatch)
            assert mismatch <= max(2, (w * h) // 100000), (cid, key, mismatch)

        # QC 9종·구간·상태는 완전 일치
        assert rec["qc_flags"] == ",".join(ref.qc_flags), (cid, rec["qc_flags"], ref.qc_flags)
        assert got["qc_flags"] == list(ref.qc_flags)
        seen_flags.update(ref.qc_flags)
        assert rec["status"] == ref.status
        assert rec["grade"] == ref.grade
        assert rec["lesion_count"] == ref.lesion_count
        if ref.status == "no_leaf":
            assert rec["ratio_pct"] is rec["ratio_lo"] is rec["ratio_hi"] is rec["grade"] is None
        else:
            for k in ("ratio_pct", "ratio_lo", "ratio_hi"):
                assert abs(rec[k] - getattr(ref, k)) <= 0.001, (cid, k)
        assert abs(rec["leaf_px"] - ref.leaf_px) <= 2
        assert abs(rec["lesion_px"] - ref.lesion_px) <= 2

        # 기록 열
        ref_rec = ref.to_record_dict()
        for k in ("schema_version", "leaf_method", "lesion_method", "params_hash", "work_w", "work_h",
                  "image_w", "image_h", "file_sha256", "model_sha", "disclaimer_code", "px_per_cm"):
            assert rec[k] == ref_rec[k], (cid, k)
        assert rec["engine"] == "wasm_unet"
        extra = json.loads(rec["extra_json"])
        assert extra["qc_flags_available"] is True
        assert extra["profile_version"] == ref.extra["profile_version"]
        assert extra["multi_leaf_count"] == ref.extra["multi_leaf_count"]
        assert abs(extra["specular_ratio"] - ref.extra["specular_ratio"]) <= 1e-4
        assert abs(extra["mean_confidence"] - ref.extra["mean_confidence"]) <= 1e-4
        assert extra["model_sha16"] == ref.extra["model_sha16"]

    # 합성 사례가 QC 판정을 실제로 여러 갈래 지나가는지(같은 '없음'끼리만 비교하지 않도록)
    assert {"BLUR", "LOW_CHROMA", "MULTI_LEAF", "LEAF_TOUCHES_BORDER"} <= seen_flags, seen_flags
    print(f"unet_post parity: {len(cases)} cases, flags seen {sorted(seen_flags)}, worst mask mismatch {worst} px")


def test_web_csv_roundtrip(tmp_path: Path) -> None:
    from leaftrace.record.csv_io import read_csv
    from leaftrace.record.schema import validate_record

    rng = np.random.default_rng(C.SEED + 11)
    run = _Run(tmp_path)
    rgb = _leafy_rgb(rng, 320, 240)
    lg = _smooth_logits(rng, 256, 256)
    rows = [
        {"result_id": "a" * 16, "file_path": "leaf_01.jpg", "sample_id": "S1", "leaf_id": "L1", "condition": "default"},
        {"result_id": "b" * 16, "file_path": "=cmd|' /C calc'!A0.jpg", "sample_id": "+S2", "leaf_id": "-3",
         "condition": "@field"},
        {"result_id": "c" * 16, "file_path": "잎, \"따옴표\".png", "sample_id": "A,B", "leaf_id": "", "condition": "x\ny"},
        {"result_id": "d" * 16, "file_path": "empty.jpg", "sample_id": "", "leaf_id": "", "condition": "default",
         "no_leaf": True},
    ]
    run.add("record_csv", "csv", args={"in_h": 256, "in_w": 256, "w": 320, "h": 240, "run_id": "r" * 12, "rows": rows},
            input=rgb, logits=lg[0])
    wasm = _core_wasm()
    spec = {"cases": run.cases, **({"wasm": str(wasm)} if wasm else {})}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    assert NODE is not None
    subprocess.run([NODE, str(CLI), str(tmp_path)], check=True, timeout=600)

    raw_bytes = (tmp_path / "out_csv_raw.csv").read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    jsonl = [json.loads(line) for line in (tmp_path / "out_csv.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = read_csv(tmp_path / "out_csv_raw.csv")
    safe = read_csv(tmp_path / "out_csv_safe.csv")
    assert len(raw) == len(safe) == len(jsonl) == len(rows)
    for r_raw, r_safe, r_json in zip(raw, safe, jsonl, strict=True):
        validate_record(r_raw)
        validate_record(r_safe)
        validate_record(r_json)
        assert r_raw == r_json
        for col in C.COLS:
            v = r_raw[col]
            if isinstance(v, str) and v.startswith(("=", "+", "-", "@")):
                assert r_safe[col] == "'" + v, col
            else:
                assert r_safe[col] == v, col
    assert raw[3]["status"] == "no_leaf"
    assert raw[3]["ratio_pct"] is None and raw[3]["grade"] is None

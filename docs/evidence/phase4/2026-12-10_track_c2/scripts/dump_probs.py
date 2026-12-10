"""트랙 C-2 진단용 확률 덤프 (비용 $0, 로컬 CPU).

- 겹 검증 실사진(real95 train 마스크는 학습용 라벨) + 건강 devval 48장의 '이미지만' 추론
- devval 정답 마스크는 열지 않는다. DS-17 val·봉인 경로 없음(assert_safe_path)
- 사용: python dump_probs.py onnx  (uv 환경, ONNX 후보들)
        python dump_probs.py stage1 (시스템 파이썬 + torch, 겹별 1단계 last.pt)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(r"D:\LeafTrace_work\trackC")
NEW = Path(r"D:\LeafTrace_work\phase4_real95_nopvseg\package\leaftrace-train")
OLD = Path(r"D:\LeafTrace_work\phase4_real75_nopvseg\package\leaftrace-train")
OUT = HERE / "diag" / "probs"
FORBID = ("leaftrace_sealed", "test_manifest_pending_seal", "04_ds17_relabel", "ds17", "03_ds17_val_20")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ONNX_MODELS = {"R0_best": "leaftrace_unet.onnx", "R0_last": "leaftrace_unet_last.onnx",
               "R1_last": "leaftrace_unet_last.onnx", "R2_best": "leaftrace_unet.onnx",
               "R2_last": "leaftrace_unet_last.onnx"}


def safe(p: Path) -> Path:
    low = str(p.resolve()).lower()
    assert not any(t in low for t in FORBID), p
    return p


def rows(root):
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def load_x(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(safe(path)).convert("RGB"), dtype=np.uint8)
    assert a.shape[:2] == (256, 256), (path, a.shape)
    x = (a.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def softmax(z):
    z = z - z.max(0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(0, keepdims=True)


def main(mode: str) -> None:
    global ONNX_MODELS
    if mode.startswith("onnx:"):
        ONNX_MODELS = {f"{c}_last": "leaftrace_unet_last.onnx" for c in mode[5:].split(",")}
        mode = "onnx"
    split = list(csv.DictReader(open(HERE / "packages" / "cv_split.csv", encoding="utf-8")))
    healthy = [r for r in rows(OLD) if r["split"] == "devval" and r["source_type"] == "ds18_healthy"]
    assert len(healthy) == 48
    OUT.mkdir(parents=True, exist_ok=True)
    folds = sorted({int(r["fold"]) for r in split})

    if mode == "onnx":
        import onnxruntime as ort

        def runners():
            for name, fn in ONNX_MODELS.items():
                rec = name.split("_")[0]
                for f in folds:
                    s = ort.InferenceSession(str(HERE / "out" / f"{rec}_f{f}" / fn), providers=["CPUExecutionProvider"])
                    iname, oname = s.get_inputs()[0].name, s.get_outputs()[0].name
                    yield name, f, lambda x, s=s, i=iname, o=oname: s.run([o], {i: x})[0][0]
    else:
        import torch

        sys.path.insert(0, str(HERE / "pylib"))
        import segmentation_models_pytorch as smp

        def runners():
            for f in folds:
                ck = torch.load(HERE / "s1out" / f"f{f}" / "last.pt", map_location="cpu", weights_only=False)
                assert str(ck.get("arch") or "unet") == "unet", ck.get("arch")
                enc = str(ck.get("encoder") or "tu-tf_mobilenetv3_small_100")
                assert enc == "tu-tf_mobilenetv3_small_100", enc
                m = smp.Unet(enc, encoder_weights=None, in_channels=3, classes=3)
                m.load_state_dict(ck["model"])
                m.eval()

                def fwd(x, m=m):
                    with torch.no_grad():
                        return m(torch.from_numpy(x)).numpy()[0]

                yield "S1_last", f, fwd

    store = {}
    for name, f, fwd in runners():
        d = store.setdefault(name, {"real": {}, "healthy": {}})
        for r in [r for r in split if int(r["fold"]) == f]:
            d["real"][r["image"]] = softmax(fwd(load_x(NEW / r["image"])).astype(np.float32)).astype(np.float16)
        for r in healthy:
            d["healthy"].setdefault(r["image"], []).append(
                softmax(fwd(load_x(OLD / r["image"])).astype(np.float32)).astype(np.float16))
        print(name, f, flush=True)
    for name, d in store.items():
        real_keys = sorted(d["real"])
        h_keys = sorted(d["healthy"])
        np.savez_compressed(
            OUT / f"{name}.npz",
            real_keys=np.array(real_keys), real=np.stack([d["real"][k] for k in real_keys]),
            healthy_keys=np.array(h_keys), healthy=np.stack([np.stack(d["healthy"][k]) for k in h_keys]))
        print("saved", name)


if __name__ == "__main__":
    main(sys.argv[1])

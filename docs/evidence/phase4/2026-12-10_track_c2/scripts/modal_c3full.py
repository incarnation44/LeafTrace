"""C3 최종 1단계 재학습: 실사진 95장 전체, 2시드 (Modal A10G).

스크립트는 저장소 커밋 67aa4d5 의 tools/phase4/train_unet_kaggle.py 그대로(SHA assert).
체크포인트는 교차검증과 같게 last 고정. DS-17 val·봉인 경로 없음.
"""
import hashlib, json, pathlib, subprocess, time, zipfile
import modal

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT_SHA256 = "96a8b6775e0e351980499a911375b4f8656ae30423b41ba6af8ca3622cdce342"
ZIP_SHA256 = "13342f77ad1984232a5ba4a5020fe1869531126d14f145d38710a4dcf19dfb85"
MAN_SHA256 = "b4bbe60545fa6dbde8f8416ff5d63098d16e35f45cbed449ddc81c664ceb6fdd"
SEEDS = ["20261128", "20261127"]
ARGS = ["--backbone", "b1", "--train-size", "256", "--patience", "1000", "--batch-size", "16",
        "--select-metric", "real_dice", "--num-workers", "2", "--epochs", "60", "--lr", "3e-4",
        "--loss", "nd02_area_ce2", "--aug-preset", "default"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "segmentation-models-pytorch==0.6.0", "timm>=1.0.20",
                 "onnx", "onnxruntime", "onnxscript", "pandas", "numpy", "pillow", "opencv-python-headless")
    .apt_install("libgl1", "libglib2.0-0")
    .add_local_file(HERE / "train_unet_kaggle_c3repo.py", "/app/train_unet_kaggle.py")
)
vol = modal.Volume.from_name("leaftrace-c3full", create_if_missing=True)
app = modal.App("leaftrace-c3full", image=image)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=12 * 60, retries=0, volumes={"/vol": vol})
def train(seed: str):
    t0 = time.time()
    script = pathlib.Path("/app/train_unet_kaggle.py")
    assert sha256(script) == SCRIPT_SHA256
    zp = pathlib.Path("/vol/data/s1_full.zip")
    assert sha256(zp) == ZIP_SHA256
    data = pathlib.Path("/tmp/data")
    with zipfile.ZipFile(zp) as z:
        z.extractall(data)
    man = sorted(data.rglob("manifest.csv"))
    assert len(man) == 1 and sha256(man[0]) == MAN_SHA256
    out = pathlib.Path(f"/vol/out/c3_full_s{seed}")
    out.mkdir(parents=True, exist_ok=True)
    base = [*ARGS, "--seed", seed, "--data-root", str(man[0].parent), "--out-dir", str(out)]

    def run(a):
        with open(out / "run.log", "a") as log:
            log.write("$ " + " ".join(a) + "\n"); log.flush()
            subprocess.run(["python", str(script), *a], check=True, stdout=log, stderr=subprocess.STDOUT)
        vol.commit()

    if not (out / "train_report.json").is_file():
        run(["--mode", "train", *base])
    if not (out / "MODEL_MANIFEST_last.json").is_file():
        run(["--mode", "export", "--export-ckpt", "last", *base])
    rec = {"seed": seed, "script_sha256": SCRIPT_SHA256, "script_commit": "67aa4d5", "zip_sha256": ZIP_SHA256,
           "manifest_sha256": MAN_SHA256, "args": ARGS, "onnx_sha256": {p.name: sha256(p) for p in out.glob("*.onnx")},
           "last_pt_sha256": sha256(out / "last.pt"), "wall_sec": round(time.time() - t0, 1)}
    (out / "modal_run.json").write_text(json.dumps(rec, indent=2)); vol.commit()
    return rec


@app.local_entrypoint()
def main():
    with open(HERE / "modal_records_c3full.jsonl", "a", encoding="utf-8") as fp:
        for rec in train.map(SEEDS, return_exceptions=True):
            print(rec, flush=True)
            if not isinstance(rec, BaseException):
                fp.write(json.dumps(rec) + "\n")

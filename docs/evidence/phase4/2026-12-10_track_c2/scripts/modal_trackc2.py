"""트랙 C-2 5겹 교차검증: 1단계만, 후보 4개 (Modal A10G).

1단계: 겹마다 합성 + (그 겹을 뺀) 실사진으로 60에폭 → last.pt
2단계: 겹별 1단계 last.pt 에서 R0~R4 파인튜닝 → best/last ONNX

비용 안전장치
- GPU A10G, CPU 4, 메모리 16 GiB. 시간당 약 $2.05(가격표 최고값 기준)
- 1단계 제한 18분, 2단계 제한 6분, 재시도 없음 → 최악 30런 전부 제한까지 가도 약 $8.2
- 로컬 진입점이 끝난 런의 wall 시간으로 누적 비용을 추정해 $9 를 넘기면 남은 2단계를 내지 않는다
입력은 모두 SHA-256 assert 후 사용. DS-17 val·봉인 데이터 경로는 없다.
"""

import hashlib
import json
import pathlib
import subprocess
import time
import zipfile

import modal

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT_SHA256 = "f20948557d6ab24e8c9d3f57eb56408ca0cd6e6da350cb723b53bfa5791ab057"
SUMMARY = json.loads((HERE / "packages" / "cv_summary.json").read_text(encoding="utf-8"))
ZIP_SHA = {}
MAN_SHA = {}
for f in SUMMARY["folds"]:
    for key in ("stage1", "stage2_h19", "stage2_h10"):
        ZIP_SHA[f[key]["name"]] = f[key]["zip_sha256"]
        MAN_SHA[f[key]["name"]] = f[key]["manifest_sha256"]
FOLDS = list(range(len(SUMMARY["folds"])))
SEED = 20261128
BASE = ["--backbone", "b1", "--train-size", "256", "--patience", "1000", "--batch-size", "16",
        "--select-metric", "real_dice", "--num-workers", "2", "--seed", str(SEED)]
STAGE1_ARGS = ["--epochs", "60", "--lr", "3e-4", "--loss", "nd02", "--aug-preset", "default"]
RECIPES = {
    "R0": ("h19", ["--loss", "nd02", "--aug-preset", "default", "--lr", "3e-5", "--epochs", "15"]),
    "R1": ("h19", ["--loss", "edge_small", "--aug-preset", "default", "--lr", "3e-5", "--epochs", "15"]),
    "R2": ("h10", ["--loss", "nd02", "--aug-preset", "color_strong", "--lr", "1e-5", "--epochs", "6"]),
    "R3": ("h10", ["--loss", "edge_small", "--aug-preset", "color_strong", "--lr", "1e-5", "--epochs", "6"]),
    "R4": ("h10", ["--loss", "focal_tversky", "--aug-preset", "color_strong", "--lr", "1e-5", "--epochs", "6"]),
}
EXPORT_CKPTS = ["best", "last"]
RATE_PER_SEC = 0.000306 + 4 * 0.00003942 + 16 * 0.00000667  # 가격표 최고값
BUDGET_STOP = 6.0

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "segmentation-models-pytorch==0.6.0", "timm>=1.0.20",
        "onnx", "onnxruntime", "onnxscript", "pandas", "numpy", "pillow",
        "opencv-python-headless",
    )
    .apt_install("libgl1", "libglib2.0-0")
    .add_local_file(HERE / "train_unet_kaggle_c2.py", "/app/train_unet_kaggle_c2.py")
    .add_local_file(HERE / "packages" / "cv_summary.json", "/root/packages/cv_summary.json")
)
vol = modal.Volume.from_name("leaftrace-trackc2", create_if_missing=True)
app = modal.App("leaftrace-trackc2", image=image)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _prep(name):
    script = pathlib.Path("/app/train_unet_kaggle_c2.py")
    ssha = sha256(script)
    assert ssha == SCRIPT_SHA256, f"script sha mismatch {ssha}"
    zp = pathlib.Path(f"/vol/data/{name}.zip")
    zsha = sha256(zp)
    assert zsha == ZIP_SHA[name], f"zip sha mismatch {name} {zsha}"
    data = pathlib.Path(f"/tmp/data_{name}")
    if not data.exists():
        with zipfile.ZipFile(zp) as z:
            z.extractall(data)
    manifests = sorted(data.rglob("manifest.csv"))
    assert len(manifests) == 1, manifests
    msha = sha256(manifests[0])
    assert msha == MAN_SHA[name], f"manifest sha mismatch {name} {msha}"
    return script, ssha, manifests[0].parent, zsha, msha


def _run(script, out, args):
    with open(out / "run.log", "a") as log:
        log.write("$ " + " ".join(args) + "\n")
        log.flush()
        subprocess.run(["python", str(script), *args], check=True, stdout=log, stderr=subprocess.STDOUT)
    vol.commit()


CANDS = {
    "C0": ("20261127", ["--loss", "nd02", "--aug-preset", "default"]),
    "C1": ("20261128", ["--loss", "nd02", "--aug-preset", "color_strong"]),
    "C2": ("20261128", ["--loss", "nd02_area", "--aug-preset", "default"]),
    "C3": ("20261128", ["--loss", "nd02_area_ce2", "--aug-preset", "default"]),
}
C2_COMMON = ["--backbone", "b1", "--train-size", "256", "--patience", "1000", "--batch-size", "16",
             "--select-metric", "real_dice", "--num-workers", "2", "--epochs", "60", "--lr", "3e-4"]


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=12 * 60, retries=0, volumes={"/vol": vol})
def stage1c(cand: str, fold: int):
    t0 = time.time()
    seed, cargs = CANDS[cand]
    name = f"s1_f{fold}"
    script, ssha, root, zsha, msha = _prep(name)
    out = pathlib.Path(f"/vol/c2/{cand}_f{fold}")
    out.mkdir(parents=True, exist_ok=True)
    base = [*C2_COMMON, "--seed", seed, "--data-root", str(root), "--out-dir", str(out)]
    if not (out / "train_report.json").is_file():
        _run(script, out, ["--mode", "train", *base, *cargs])
    if not (out / "MODEL_MANIFEST_last.json").is_file():
        _run(script, out, ["--mode", "export", "--export-ckpt", "last", *base])
    onnx = {p.name: sha256(p) for p in sorted(out.glob("*.onnx"))}
    rec = {"stage": "c2", "cand": cand, "fold": fold, "seed": seed, "package": name, "zip_sha256": zsha,
           "manifest_sha256": msha, "script_sha256": ssha, "args": C2_COMMON + cargs, "onnx_sha256": onnx,
           "last_pt_sha256": sha256(out / "last.pt"), "gpu": "A10G", "cpu": 4, "memory_mib": 16384,
           "wall_sec": round(time.time() - t0, 1)}
    (out / "modal_run.json").write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.local_entrypoint()
def main():
    log = HERE / "modal_records_c2.jsonl"
    spent = 0.0
    jobs = [(c, f) for c in CANDS for f in FOLDS]
    for rec in stage1c.starmap(jobs, return_exceptions=True):
        if isinstance(rec, BaseException):
            print("error", rec)
            continue
        spent += rec["wall_sec"] * RATE_PER_SEC
        rec["est_cost_cum_usd"] = round(spent, 3)
        with open(log, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("done", rec["cand"], rec["fold"], rec["wall_sec"], f"${spent:.2f}", flush=True)
        if spent > BUDGET_STOP:
            print("budget stop", spent)
            return
    print("estimated total", round(spent, 2))

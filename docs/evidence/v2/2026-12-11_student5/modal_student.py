"""v2 2단계 학생 5겹 (Modal A10G, C3와 같은 학습 코드·구조·입력 256).

변형 2개 × 겹 5개:
  SA: nd02_area_ce2 (면적비 λ 0.5, C3와 같은 손실) — 가짜 라벨 추가 효과만 본다
  SB: nd02_area4_ce2 (면적비 λ 2.0) — 면적 손실 강화
공통: b1(U-Net + MobileNetV3-Small), 256, 배치 16, lr 3e-4, 40에폭, real-repeat 3, last.pt 내보내기, 시드 20261128.
비용 안전장치: A10G + CPU 4 + 16 GiB 시간당 약 $2.05, 함수 제한 25분, 재시도 없음.
끝난 런의 wall 시간으로 누적 비용을 추정해 $6.5를 넘기면 남은 결과를 기다리지 않고 멈춘다.
"""

import hashlib
import json
import pathlib
import subprocess
import time
import zipfile

import modal

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT_SHA256 = "756d3fb03c59991bf7bf6d3a3e717a71dd3eecb4979cb2540a9a1a39c1c23299"
BUILD_JSON = HERE / "build_all.json" if (HERE / "build_all.json").exists() else pathlib.Path("/app/build_all.json")
BUILD = {b["name"]: b for b in json.loads(BUILD_JSON.read_text(encoding="utf-8"))}
SEED = "20261128"
COMMON = ["--backbone", "b1", "--train-size", "256", "--patience", "1000", "--batch-size", "16",
          "--select-metric", "real_dice", "--num-workers", "3", "--epochs", "40", "--lr", "3e-4",
          "--real-repeat", "3", "--aug-preset", "default", "--seed", SEED]
VARIANTS = {"SA": ["--loss", "nd02_area_ce2"], "SB": ["--loss", "nd02_area4_ce2"], "SX": ["--loss", "nd02_area4_ce2"]}  # SX: 1에폭 점검용
RATE_PER_SEC = 0.000306 + 4 * 0.00003942 + 16 * 0.00000667
BUDGET_STOP = 6.5

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "segmentation-models-pytorch==0.6.0", "timm>=1.0.20",
        "onnx", "onnxruntime", "onnxscript", "pandas", "numpy", "pillow", "opencv-python-headless",
    )
    .apt_install("libgl1", "libglib2.0-0")
    .add_local_file(HERE / "train_student.py", "/app/train_student.py")
    .add_local_file(HERE / "build_all.json", "/app/build_all.json")
)
vol = modal.Volume.from_name("leaftrace-v2-student", create_if_missing=True)
app = modal.App("leaftrace-v2-student", image=image)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _run(script, out, args):
    with open(out / "run.log", "a") as log:
        log.write("$ " + " ".join(args) + "\n")
        log.flush()
        subprocess.run(["python", str(script), *args], check=True, stdout=log, stderr=subprocess.STDOUT)
    vol.commit()


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=25 * 60, retries=0, volumes={"/vol": vol})
def student(variant: str, name: str, epochs: int = 40):
    t0 = time.time()
    script = pathlib.Path("/app/train_student.py")
    assert sha256(script) == SCRIPT_SHA256
    zp = pathlib.Path(f"/vol/data/{name}.zip")
    assert sha256(zp) == BUILD[name]["zip_sha256"], name
    data = pathlib.Path(f"/tmp/data_{name}")
    with zipfile.ZipFile(zp) as z:
        z.extractall(data)
    root = data / "leaftrace-train"
    assert sha256(root / "manifest.csv") == BUILD[name]["manifest_sha256"]
    out = pathlib.Path(f"/vol/out/{variant}_{name}")
    out.mkdir(parents=True, exist_ok=True)
    args = [a if a != "40" else str(epochs) for a in COMMON]
    base = [*args, "--data-root", str(root), "--out-dir", str(out)]
    if not (out / "train_report.json").is_file():
        _run(script, out, ["--mode", "train", *base, *VARIANTS[variant]])
    if not (out / "MODEL_MANIFEST_last.json").is_file():
        _run(script, out, ["--mode", "export", "--export-ckpt", "last", *base])
    rec = {"variant": variant, "package": name, "zip_sha256": BUILD[name]["zip_sha256"],
           "manifest_sha256": BUILD[name]["manifest_sha256"], "script_sha256": SCRIPT_SHA256,
           "args": args + VARIANTS[variant], "onnx_sha256": {p.name: sha256(p) for p in sorted(out.glob("*.onnx"))},
           "last_pt_sha256": sha256(out / "last.pt"), "gpu": "A10G", "wall_sec": round(time.time() - t0, 1)}
    (out / "modal_run.json").write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.local_entrypoint()
def main(names: str = "st_f0,st_f1,st_f2,st_f3,st_f4", variants: str = "SA,SB", epochs: int = 40):
    log = HERE / "modal_records.jsonl"
    spent = 0.0
    jobs = [(v, n, epochs) for v in variants.split(",") for n in names.split(",")]
    for rec in student.starmap(jobs, return_exceptions=True):
        if isinstance(rec, BaseException):
            print("error", repr(rec)[:500], flush=True)
            continue
        spent += rec["wall_sec"] * RATE_PER_SEC
        rec["est_cost_cum_usd"] = round(spent, 3)
        with open(log, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("done", rec["variant"], rec["package"], rec["wall_sec"], f"${spent:.2f}", flush=True)
        if spent > BUDGET_STOP:
            print("budget stop", spent)
            return
    print("estimated total", round(spent, 2))

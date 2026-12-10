"""트랙 C 5겹 교차검증 학습 (Modal A10G).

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
SCRIPT_SHA256 = "78419aa217f65417c417f1682a3ab4641dd8ee71c407de0d7ba4d73d9e92400e"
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
BUDGET_STOP = 9.0

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "segmentation-models-pytorch==0.6.0", "timm>=1.0.20",
        "onnx", "onnxruntime", "onnxscript", "pandas", "numpy", "pillow",
        "opencv-python-headless",
    )
    .apt_install("libgl1", "libglib2.0-0")
    .add_local_file(HERE / "train_unet_kaggle_ft.py", "/app/train_unet_kaggle_ft.py")
    .add_local_file(HERE / "packages" / "cv_summary.json", "/root/packages/cv_summary.json")
)
vol = modal.Volume.from_name("leaftrace-trackc", create_if_missing=True)
app = modal.App("leaftrace-trackc", image=image)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _prep(name):
    script = pathlib.Path("/app/train_unet_kaggle_ft.py")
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


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=18 * 60, retries=0, volumes={"/vol": vol})
def stage1(fold: int):
    t0 = time.time()
    name = f"s1_f{fold}"
    script, ssha, root, zsha, msha = _prep(name)
    out = pathlib.Path(f"/vol/s1/f{fold}")
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "train_report.json").is_file():
        _run(script, out, ["--mode", "train", *BASE, *STAGE1_ARGS, "--data-root", str(root), "--out-dir", str(out)])
    last_sha = sha256(out / "last.pt")
    rec = {"stage": 1, "fold": fold, "package": name, "zip_sha256": zsha, "manifest_sha256": msha,
           "script_sha256": ssha, "args": BASE + STAGE1_ARGS, "last_pt_sha256": last_sha,
           "gpu": "A10G", "cpu": 4, "memory_mib": 16384, "wall_sec": round(time.time() - t0, 1)}
    (out / "modal_run.json").write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=6 * 60, retries=0, volumes={"/vol": vol})
def stage2(fold: int, recipe: str, init_sha: str):
    t0 = time.time()
    hset, rargs = RECIPES[recipe]
    name = f"s2_f{fold}_{hset}"
    script, ssha, root, zsha, msha = _prep(name)
    init = pathlib.Path(f"/vol/s1/f{fold}/last.pt")
    isha = sha256(init)
    assert isha == init_sha, f"init sha mismatch {fold} {isha}"
    out = pathlib.Path(f"/vol/s2/{recipe}_f{fold}")
    out.mkdir(parents=True, exist_ok=True)
    base = [*BASE, "--data-root", str(root), "--out-dir", str(out)]
    if not (out / "train_report.json").is_file():
        _run(script, out, ["--mode", "train", *base, *rargs, "--init-from", str(init)])
    for role in EXPORT_CKPTS:
        man = "MODEL_MANIFEST.json" if role == "best" else f"MODEL_MANIFEST_{role}.json"
        if not (out / man).is_file():
            _run(script, out, ["--mode", "export", "--export-ckpt", role, *base])
    onnx = {p.name: sha256(p) for p in sorted(out.glob("*.onnx"))}
    rec = {"stage": 2, "fold": fold, "recipe": recipe, "package": name, "zip_sha256": zsha,
           "manifest_sha256": msha, "script_sha256": ssha, "init_sha256": isha,
           "args": BASE + rargs, "onnx_sha256": onnx, "gpu": "A10G", "cpu": 4, "memory_mib": 16384,
           "wall_sec": round(time.time() - t0, 1)}
    (out / "modal_run.json").write_text(json.dumps(rec, indent=2))
    vol.commit()
    return rec


@app.local_entrypoint()
def main(phase: str = "all"):
    log = HERE / "modal_records.jsonl"
    spent = 0.0

    def note(rec):
        nonlocal spent
        spent += rec["wall_sec"] * RATE_PER_SEC
        rec["est_cost_cum_usd"] = round(spent, 3)
        with open(log, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("done", rec.get("stage"), rec.get("fold"), rec.get("recipe", ""), rec["wall_sec"], f"${spent:.2f}")

    init = {}
    if phase in ("all", "s1"):
        for rec in stage1.map(FOLDS, return_exceptions=True):
            if isinstance(rec, BaseException):
                print("stage1 error", rec)
                continue
            note(rec)
            init[rec["fold"]] = rec["last_pt_sha256"]
    if phase == "s2":
        for f in FOLDS:
            init[f] = json.loads(
                subprocess.run(["modal", "volume", "get", "leaftrace-trackc", f"s1/f{f}/modal_run.json", "-"],
                               capture_output=True, text=True, check=True).stdout)["last_pt_sha256"]
    if phase in ("all", "s2"):
        missing = [f for f in FOLDS if f not in init]
        assert not missing, f"stage1 missing folds {missing}"
        if spent > BUDGET_STOP:
            print("budget stop before stage2", spent)
            return
        jobs = [(f, r, init[f]) for r in RECIPES for f in FOLDS]
        for rec in stage2.starmap(jobs, return_exceptions=True):
            if isinstance(rec, BaseException):
                print("stage2 error", rec)
                continue
            note(rec)
    print("estimated total", round(spent, 2))

"""v2 스모크 테스트: DINOv2 ViT-B/14 registers(고정) + 가벼운 분할 헤드, L40S 1회, 함수 timeout 900초.

1) 실사진 겹 1~4(76장) + 건강 잎 76장으로 헤드만 짧게 학습
2) 겹 0(19장)으로 Dice·MAE (eval_oof.py와 같은 정의, 256 격자)
3) 가짜 라벨 후보 200장에 TTA 4종 추론, 장당 시간·불확실도 기록
가중치는 이미지 빌드 단계(CPU)에서 받고 SHA-256을 ADR-016 값과 비교한다. Volume은 쓰지 않는다.
"""

import io
import json
import pathlib
import time
import zipfile

import modal

HERE = pathlib.Path(__file__).resolve().parent
REPO = "facebook/dinov2-with-registers-base"
REVISION = "a1d738ccfa7ae170945f210395d99dde8adb1805"
WEIGHT_SHA = "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362"


def fetch_weights():
    import hashlib

    from huggingface_hub import snapshot_download

    p = pathlib.Path(snapshot_download(REPO, revision=REVISION, local_dir="/weights"))
    h = hashlib.sha256((p / "model.safetensors").read_bytes()).hexdigest()
    assert h == WEIGHT_SHA, f"weight sha mismatch {h}"
    print("weights ok", h)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.48.3", "huggingface_hub", "safetensors", "numpy<2.3", "pillow")
    .run_function(fetch_weights)
    .add_local_dir(HERE / "data", "/data")
)
app = modal.App("leaftrace-v2-smoke", image=image)


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=900)
def smoke(train_seconds: int = 330) -> bytes:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import Dinov2WithRegistersModel

    t0 = time.time()
    log = []

    def say(*a):
        s = f"[{time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    torch.manual_seed(20261210)
    np.random.seed(20261210)
    dev = "cuda"
    say("gpu", torch.cuda.get_device_name(0), "torch", torch.__version__)
    S = 448
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    inputs = json.loads((pathlib.Path("/data") / "inputs.json").read_text()) if (pathlib.Path("/data") / "inputs.json").exists() else None

    def load_pair(folder, stem):
        img = np.asarray(Image.open(f"/data/{folder}/{stem}_image.png").convert("RGB"))
        m = np.asarray(Image.open(f"/data/{folder}/{stem}_mask.png"))
        return img, m

    real_names = sorted({p.name.rsplit("_", 1)[0] for p in pathlib.Path("/data/real").glob("*_image.png")})
    healthy_names = sorted({p.name.rsplit("_", 1)[0] for p in pathlib.Path("/data/healthy").glob("*_image.png")})
    fold = json.loads(pathlib.Path("/data/folds.json").read_text())
    train = [load_pair("real", n) for n in real_names if fold[n] != 0] + [load_pair("healthy", n) for n in healthy_names]
    val = [(n, *load_pair("real", n)) for n in real_names if fold[n] == 0]
    say("train", len(train), "val", len(val))
    assert len(val) == 19 and len(train) == 152

    X = torch.tensor(np.stack([t[0] for t in train])).permute(0, 3, 1, 2).float().div(255)
    Y = torch.tensor(np.stack([t[1] for t in train])).long()
    assert int(Y.max()) <= 2

    bb = Dinov2WithRegistersModel.from_pretrained("/weights").to(dev).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    C = bb.config.hidden_size
    R = bb.config.num_register_tokens

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleList([nn.Conv2d(C, 128, 1) for _ in range(4)])
            self.fuse = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU())
            self.mid = nn.Sequential(nn.Conv2d(256, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
            self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                                      nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
            self.out = nn.Sequential(nn.Conv2d(96, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 3, 1))

        def forward(self, x):
            B, _, H, W = x.shape
            n = H // 14
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hs = bb(pixel_values=x, output_hidden_states=True).hidden_states
            feats = []
            for i, layer in enumerate((3, 6, 9, 12)):
                h = hs[layer]
                assert h.shape[1] == 1 + R + n * n, h.shape
                h = h[:, 1 + R:, :].float().transpose(1, 2).reshape(B, C, n, n)
                feats.append(self.proj[i](h))
            f = self.fuse(torch.cat(feats, 1))
            f = self.mid(F.interpolate(f, scale_factor=4, mode="bilinear", align_corners=False))
            f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
            return self.out(torch.cat([f, self.stem(x)], 1))

    head = Head().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    cw = torch.tensor([1.0, 1.0, 2.0], device=dev)

    def prep(x):
        x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        return (x - MEAN) / STD

    say("setup done")
    t_train = time.time()
    step, losses, BS = 0, [], 16
    head.train()
    while time.time() - t_train < train_seconds:
        idx = torch.randint(0, len(X), (BS,))
        x, y = X[idx].to(dev), Y[idx].to(dev)
        k = int(torch.randint(0, 4, (1,)))
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
        if torch.rand(1) < 0.5:
            x, y = x.flip(3), y.flip(2)
        x = prep(x)
        y = F.interpolate(y[:, None].float(), size=(S, S), mode="nearest")[:, 0].long()
        logits = head(x)
        ce = F.cross_entropy(logits, y, weight=cw)
        pl = logits.softmax(1)[:, 2]
        gl = (y == 2).float()
        dl = 1 - (2 * (pl * gl).sum() + 1) / (pl.sum() + gl.sum() + 1)
        loss = ce + dl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))
        step += 1
        if step % 25 == 0:
            say("step", step, "loss", round(sum(losses[-25:]) / 25, 4))
    train_sec = time.time() - t_train
    say("train done steps", step, "sec", round(train_sec, 1), "img/s", round(step * BS / train_sec, 1))

    head.eval()

    @torch.no_grad()
    def predict(rgb_u8):
        x = torch.tensor(rgb_u8).permute(2, 0, 1)[None].float().div(255).to(dev)
        h0, w0 = rgb_u8.shape[:2]
        x = prep(x)
        probs = []
        for fl in ((), (3,), (2,), (2, 3)):
            xi = x.flip(fl) if fl else x
            p = head(xi).float().softmax(1)
            probs.append(p.flip(fl) if fl else p)
        P = torch.stack(probs)
        mean = F.interpolate(P.mean(0), size=(h0, w0), mode="bilinear", align_corners=False)[0]
        var = F.interpolate(P[:, :, 2].var(0, unbiased=False)[:, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0]
        return mean.cpu().numpy(), var.cpu().numpy()

    def dice(a, b):
        s = int(a.sum()) + int(b.sum())
        return None if s == 0 else 2.0 * int((a & b).sum()) / s

    per, ds, errs = [], [], []
    for n, rgb, gt in val:
        mean, _ = predict(rgb)
        pred = mean.argmax(0)
        gl, gs, pl, ps = gt >= 1, gt == 2, pred >= 1, pred == 2
        d = dice(gs, ps)
        gr = 100.0 * gs.sum() / max(1, gl.sum())
        pr = 100.0 * ps.sum() / pl.sum() if pl.sum() else None
        e = abs(pr - gr) if pr is not None else 100.0
        if d is not None:
            ds.append(d)
        errs.append(e)
        per.append({"name": n, "dice": None if d is None else round(d, 4), "gt_ratio": round(float(gr), 2),
                    "pred_ratio": None if pr is None else round(float(pr), 2), "abs_err_pp": round(float(e), 2)})
    fold0 = {"n": len(val), "dice_mean": round(float(np.mean(ds)), 4), "mae_pp": round(float(np.mean(errs)), 3), "per_image": per}
    say("fold0 dice", fold0["dice_mean"], "mae", fold0["mae_pp"])

    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)
    pool_rows = []
    torch.cuda.synchronize()
    t_inf = time.time()
    for p in sorted(pathlib.Path("/data/pool").glob("*.jpg")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        mean, var = predict(rgb)
        pred = mean.argmax(0).astype(np.uint8)
        leaf = pred >= 1
        ratio = 100.0 * (pred == 2).sum() / leaf.sum() if leaf.sum() else None
        unc = float(var[leaf].mean()) if leaf.any() else None
        conf = float(mean.max(0)[leaf].mean()) if leaf.any() else None
        b = io.BytesIO()
        Image.fromarray(pred).save(b, "PNG")
        zf.writestr(f"masks/{p.stem}.png", b.getvalue())
        b = io.BytesIO()
        Image.fromarray((mean[2] * 255).round().astype(np.uint8)).save(b, "PNG")
        zf.writestr(f"lesion_prob/{p.stem}.png", b.getvalue())
        pool_rows.append({"name": p.stem, "ratio": None if ratio is None else round(float(ratio), 3),
                          "tta_var": None if unc is None else round(unc, 6), "mean_conf": None if conf is None else round(conf, 4)})
    torch.cuda.synchronize()
    inf_sec = time.time() - t_inf
    say("pool infer", len(pool_rows), "sec", round(inf_sec, 1), "ms/img (TTA4)", round(1000 * inf_sec / len(pool_rows), 1))

    summary = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "input_size": S, "batch": BS,
        "train_steps": step, "train_sec": round(train_sec, 1), "train_img_per_sec": round(step * BS / train_sec, 2),
        "loss_first50": round(float(np.mean(losses[:50])), 4), "loss_last50": round(float(np.mean(losses[-50:])), 4),
        "losses_every25": [round(float(np.mean(losses[i:i + 25])), 4) for i in range(0, len(losses), 25)],
        "fold0": fold0, "pool": pool_rows, "pool_infer_sec": round(inf_sec, 2),
        "pool_ms_per_img_tta4": round(1000 * inf_sec / len(pool_rows), 2),
        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "container_sec": round(time.time() - t0, 1),
        "log": log,
    }
    zf.writestr("summary.json", json.dumps(summary, indent=1))
    zf.close()
    return buf.getvalue()


@app.local_entrypoint()
def main(train_seconds: int = 330):
    t = time.time()
    data = smoke.remote(train_seconds)
    (HERE / "result.zip").write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(HERE / "result")
    print("wall sec", round(time.time() - t, 1))

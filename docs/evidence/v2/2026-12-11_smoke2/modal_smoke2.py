"""v2 2차 스모크: DINOv2 ViT-B/14 registers(고정) + 고해상도 CNN 가지 U자 디코더, 644 px, L40S 1회, timeout 900초.

1차와 달라진 점
- 입력 448 → 644 px (특징 격자 32×32 → 46×46)
- 디코더: 전체·1/2·1/4·1/8 해상도 CNN 가지를 ViT 특징과 단계별로 합친다(작은 병반용)
- 그늘·밝기 증강(그늘 과검 대책), 학습 330초 → 480초, 마지막 20%는 lr 감소
반환: 겹 0 예측 마스크 19장, 건강 devval 48장 마스크, A/B 50장 마스크·병반 확률·TTA 분산. 지표 계산은 로컬에서 C3와 같은 코드로 한다.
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
app = modal.App("leaftrace-v2-smoke2", image=image)
DATA = "/data"
WEIGHTS = "/weights"


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=900)
def smoke(train_seconds: int = 480, size: int = 644, dev: str = "cuda") -> bytes:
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

    torch.manual_seed(20261211)
    np.random.seed(20261211)
    cuda = dev == "cuda"
    say("device", torch.cuda.get_device_name(0) if cuda else "cpu", "torch", torch.__version__)
    S = size
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    D = pathlib.Path(DATA)

    def load_pair(folder, stem):
        return (np.asarray(Image.open(D / folder / f"{stem}_image.png").convert("RGB")),
                np.asarray(Image.open(D / folder / f"{stem}_mask.png")))

    real_names = sorted({p.name.rsplit("_", 1)[0] for p in (D / "real").glob("*_image.png")})
    healthy_names = sorted({p.name.rsplit("_", 1)[0] for p in (D / "healthy").glob("*_image.png")})
    fold = json.loads((D / "folds.json").read_text())
    train = [load_pair("real", n) for n in real_names if fold[n] != 0] + [load_pair("healthy", n) for n in healthy_names]
    val = [(n, load_pair("real", n)[0]) for n in real_names if fold[n] == 0]
    assert len(val) == 19 and len(train) == 152
    X = torch.tensor(np.stack([t[0] for t in train])).permute(0, 3, 1, 2).float().div(255)
    Y = torch.tensor(np.stack([t[1] for t in train])).long()
    assert int(Y.max()) <= 2

    bb = Dinov2WithRegistersModel.from_pretrained(WEIGHTS).to(dev).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    C = bb.config.hidden_size
    R = bb.config.num_register_tokens

    def cbr(i, o, s=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleList([nn.Conv2d(C, 96, 1) for _ in range(4)])
            self.vit = cbr(384, 192)
            self.e1 = nn.Sequential(cbr(3, 24), cbr(24, 24))          # 1
            self.e2 = nn.Sequential(cbr(24, 48, 2), cbr(48, 48))      # 1/2
            self.e3 = nn.Sequential(cbr(48, 64, 2), cbr(64, 64))      # 1/4
            self.e4 = nn.Sequential(cbr(64, 96, 2), cbr(96, 96))      # 1/8
            self.d4 = cbr(192 + 96, 128)
            self.d3 = cbr(128 + 64, 96)
            self.d2 = cbr(96 + 48, 64)
            self.d1 = nn.Sequential(cbr(64 + 24, 48), nn.Conv2d(48, 3, 1))

        def forward(self, x):
            B, _, H, W = x.shape
            n = H // 14
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                hs = bb(pixel_values=x, output_hidden_states=True).hidden_states
            feats = []
            for i, layer in enumerate((3, 6, 9, 12)):
                h = hs[layer]
                assert h.shape[1] == 1 + R + n * n, h.shape
                feats.append(self.proj[i](h[:, 1 + R:, :].float().transpose(1, 2).reshape(B, C, n, n)))
            v = self.vit(torch.cat(feats, 1))
            s1 = self.e1(x)
            s2 = self.e2(s1)
            s3 = self.e3(s2)
            s4 = self.e4(s3)
            up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
            d = self.d4(torch.cat([up(v, s4), s4], 1))
            d = self.d3(torch.cat([up(d, s3), s3], 1))
            d = self.d2(torch.cat([up(d, s2), s2], 1))
            return self.d1(torch.cat([up(d, s1), s1], 1))

    head = Head().to(dev)
    lr0 = 1e-3
    opt = torch.optim.AdamW(head.parameters(), lr=lr0, weight_decay=1e-4)
    cw = torch.tensor([1.0, 1.0, 2.0], device=dev)

    def prep(x):
        x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
        return (x - MEAN) / STD

    def augment(x):
        # 밝기·감마, 그리고 반평면 그늘(0.45~0.85배). 그늘은 라벨을 바꾸지 않는다.
        B = x.shape[0]
        g = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.25)
        b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
        x = (x.clamp(1e-4, 1) ** g) * b
        H, W = x.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        for i in range(B):
            if torch.rand(1).item() < 0.5:
                a = torch.rand(1).item() * 6.283
                off = (torch.rand(1).item() - 0.5) * 1.2
                m = torch.sigmoid(((xx * np.cos(a) + yy * np.sin(a)) - off) * 12)
                k = 0.45 + 0.4 * torch.rand(1).item()
                x[i] = x[i] * (1 - m * (1 - k))
        return x.clamp(0, 1)

    say("setup done")
    t_train = time.time()
    step, losses, BS = 0, [], 8
    head.train()
    while (el := time.time() - t_train) < train_seconds:
        for gparam in opt.param_groups:
            gparam["lr"] = lr0 if el < 0.8 * train_seconds else lr0 * 0.1
        idx = torch.randint(0, len(X), (BS,))
        x, y = X[idx].to(dev), Y[idx].to(dev)
        k = int(torch.randint(0, 4, (1,)))
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
        if torch.rand(1) < 0.5:
            x, y = x.flip(3), y.flip(2)
        x = prep(augment(x))
        y = F.interpolate(y[:, None].float(), size=(S, S), mode="nearest")[:, 0].long()
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = head(x).float()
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
        x = prep(torch.tensor(rgb_u8).permute(2, 0, 1)[None].float().div(255).to(dev))
        h0, w0 = rgb_u8.shape[:2]
        probs = []
        for fl in ((), (3,), (2,), (2, 3)):
            xi = x.flip(fl) if fl else x
            with torch.autocast(dev, dtype=torch.bfloat16):
                p = head(xi).float().softmax(1)
            probs.append(p.flip(fl) if fl else p)
        P = torch.stack(probs)
        mean = F.interpolate(P.mean(0), size=(h0, w0), mode="bilinear", align_corners=False)[0]
        var = F.interpolate(P[:, :, 2].var(0, unbiased=False)[:, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0]
        return mean.cpu().numpy(), var.cpu().numpy()

    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)

    def put_png(path, arr):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, "PNG")
        zf.writestr(path, b.getvalue())

    t_inf = time.time()
    for n, rgb in val:
        mean, _ = predict(rgb)
        put_png(f"fold0/{n}.png", mean.argmax(0).astype(np.uint8))
    for p in sorted((D / "healthy_eval").glob("*.png")):
        mean, _ = predict(np.asarray(Image.open(p).convert("RGB")))
        put_png(f"healthy_eval/{p.stem}.png", mean.argmax(0).astype(np.uint8))
    ab = []
    for p in sorted((D / "ab").glob("*.jpg")):
        mean, var = predict(np.asarray(Image.open(p).convert("RGB")))
        pred = mean.argmax(0).astype(np.uint8)
        leaf = pred >= 1
        put_png(f"ab/masks/{p.stem}.png", pred)
        put_png(f"ab/lesion_prob/{p.stem}.png", (mean[2] * 255).round().astype(np.uint8))
        ab.append({"name": p.stem, "ratio": round(float(100.0 * (pred == 2).sum() / max(1, leaf.sum())), 3),
                   "tta_var": round(float(var[leaf].mean()), 6) if leaf.any() else None})
    if cuda:
        torch.cuda.synchronize()
    n_inf = len(val) + 48 + len(ab)
    inf_sec = time.time() - t_inf
    say("infer", n_inf, "sec", round(inf_sec, 1), "ms/img (TTA4)", round(1000 * inf_sec / n_inf, 1))
    summary = {
        "device": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__, "input_size": S, "batch": BS,
        "train_steps": step, "train_sec": round(train_sec, 1), "train_img_per_sec": round(step * BS / train_sec, 2),
        "loss_first50": round(float(np.mean(losses[:50])), 4), "loss_last50": round(float(np.mean(losses[-50:])), 4),
        "losses_every25": [round(float(np.mean(losses[i:i + 25])), 4) for i in range(0, len(losses), 25)],
        "infer_images": n_inf, "infer_ms_per_img_tta4": round(1000 * inf_sec / n_inf, 2), "ab": ab,
        "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0,
        "container_sec": round(time.time() - t0, 1), "log": log,
    }
    zf.writestr("summary.json", json.dumps(summary, indent=1))
    zf.close()
    return buf.getvalue()


@app.local_entrypoint()
def main(train_seconds: int = 480):
    t = time.time()
    data = smoke.remote(train_seconds)
    (HERE / "result.zip").write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(HERE / "result")
    print("wall sec", round(time.time() - t, 1))

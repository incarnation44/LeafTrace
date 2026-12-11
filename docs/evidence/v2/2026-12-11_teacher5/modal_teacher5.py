"""v2 본 학습 1단계: 교사 5겹(겹마다 L40S 1대, 병렬) + 가짜 라벨 3,109장.

교사 구조는 2차 스모크와 같다(DINOv2 ViT-B/14 registers 고정, 644 px, 고해상도 CNN 가지 U자 디코더, 그늘·밝기 증강).
건강 잎 과검 대책(학습 전에 정한 규칙):
  1) 건강 음성 76장 → 232장, 배치의 절반을 건강 잎으로 채운다.
  2) 겹마다 병반 임계값 t를 건강 잎 40장(healthy_cal, 학습에 안 씀)으로 고른다:
     t ∈ {0.40, 0.45, …, 0.80} 중 과검(병반 비율 > 1%) 0장이 되는 가장 작은 값, 없으면 0.80.
     판정: 잎 = p_bg < 0.5, 병반 = 잎 ∧ p_lesion ≥ t. 건강 devval 48장은 과검 측정에만 쓴다.
반환: 겹 OOF 마스크(argmax와 t 규칙), 건강 devval 마스크, 임계값 표. 가짜 라벨 확률(PNG, bg/leaf/lesion uint8)은 Volume에 겹별 zip으로 저장.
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
T_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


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
vol = modal.Volume.from_name("leaftrace-v2-teacher5", create_if_missing=True)
app = modal.App("leaftrace-v2-teacher5", image=image)
DATA = "/data"
WEIGHTS = "/weights"
OUT = "/vol"


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol})
def teacher(fold_k: int, train_seconds: int = 600, size: int = 644, dev: str = "cuda", pool_limit: int = 0) -> bytes:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from transformers import Dinov2WithRegistersModel

    t0 = time.time()
    log = []

    def say(*a):
        s = f"[f{fold_k} {time.time() - t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    torch.manual_seed(20261211 + fold_k)
    np.random.seed(20261211 + fold_k)
    cuda = dev == "cuda"
    say("device", torch.cuda.get_device_name(0) if cuda else "cpu")
    S = size
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    D = pathlib.Path(DATA)

    def load_pair(folder, stem):
        return (np.asarray(Image.open(D / folder / f"{stem}_image.png").convert("RGB")),
                np.asarray(Image.open(D / folder / f"{stem}_mask.png")))

    def stems(folder):
        return sorted({p.name.rsplit("_", 1)[0] for p in (D / folder).glob("*_image.png")})

    fold = json.loads((D / "folds.json").read_text())
    real_tr = [load_pair("real", n) for n in stems("real") if fold[n] != fold_k]
    val = [(n, load_pair("real", n)[0]) for n in stems("real") if fold[n] == fold_k]
    hl_tr = [load_pair("healthy_train", n) for n in stems("healthy_train")]
    cal = [load_pair("healthy_cal", n)[0] for n in stems("healthy_cal")]
    say("real_train", len(real_tr), "val", len(val), "healthy_train", len(hl_tr), "cal", len(cal))
    assert len(real_tr) + len(val) == 95 and len(hl_tr) == 232 and len(cal) == 40

    def to_t(pairs):
        return (torch.tensor(np.stack([p[0] for p in pairs])).permute(0, 3, 1, 2).float().div(255),
                torch.tensor(np.stack([p[1] for p in pairs])).long())

    XR, YR = to_t(real_tr)
    XH, YH = to_t(hl_tr)
    assert int(YR.max()) <= 2 and int(YH.max()) <= 1, "healthy masks must hold no lesion"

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
            self.e1 = nn.Sequential(cbr(3, 24), cbr(24, 24))
            self.e2 = nn.Sequential(cbr(24, 48, 2), cbr(48, 48))
            self.e3 = nn.Sequential(cbr(48, 64, 2), cbr(64, 64))
            self.e4 = nn.Sequential(cbr(64, 96, 2), cbr(96, 96))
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
        ir = torch.randint(0, len(XR), (BS // 2,))
        ih = torch.randint(0, len(XH), (BS // 2,))
        x = torch.cat([XR[ir], XH[ih]]).to(dev)
        y = torch.cat([YR[ir], YH[ih]]).to(dev)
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
        if step % 100 == 0:
            say("step", step, "loss", round(sum(losses[-100:]) / 100, 4))
    train_sec = time.time() - t_train
    say("train done steps", step, "sec", round(train_sec, 1))
    head.eval()

    @torch.no_grad()
    def predict(batch_u8):
        """batch_u8: (B,H,W,3) uint8 같은 크기. 반환: TTA 4종 평균 확률 (B,3,H,W) float32."""
        x = prep(torch.tensor(batch_u8).permute(0, 3, 1, 2).float().div(255).to(dev))
        h0, w0 = batch_u8.shape[1:3]
        acc = None
        for fl in ((), (3,), (2,), (2, 3)):
            xi = x.flip(fl) if fl else x
            with torch.autocast(dev, dtype=torch.bfloat16):
                p = head(xi).float().softmax(1)
            p = p.flip(fl) if fl else p
            acc = p if acc is None else acc + p
        return F.interpolate(acc / 4, size=(h0, w0), mode="bilinear", align_corners=False).cpu().numpy()

    def rule(p, t):
        leaf = p[0] < 0.5
        out = leaf.astype(np.uint8)
        out[leaf & (p[2] >= t)] = 2
        return out

    def ratio(m):
        return 100.0 * (m == 2).sum() / max(1, (m >= 1).sum())

    cal_p = [predict(c[None])[0] for c in cal]
    cal_fp = {t: int(sum(ratio(rule(p, t)) > 1.0 for p in cal_p)) for t in T_GRID}
    cal_fp_argmax = int(sum(ratio(p.argmax(0)) > 1.0 for p in cal_p))
    t_sel = next((t for t in T_GRID if cal_fp[t] == 0), T_GRID[-1])
    say("cal fp argmax", cal_fp_argmax, "by t", cal_fp, "t_sel", t_sel)

    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)

    def put_png(z, path, arr):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, "PNG")
        z.writestr(path, b.getvalue())

    def probs_png(p):
        return (p.transpose(1, 2, 0) * 255).round().clip(0, 255).astype(np.uint8)

    for n, rgb in val:
        p = predict(rgb[None])[0]
        put_png(zf, f"oof/argmax/{n}.png", p.argmax(0).astype(np.uint8))
        put_png(zf, f"oof/rule/{n}.png", rule(p, t_sel))
        put_png(zf, f"oof/probs/{n}.png", probs_png(p))
    for q in sorted((D / "healthy_eval").glob("*.png")):
        p = predict(np.asarray(Image.open(q).convert("RGB"))[None])[0]
        put_png(zf, f"healthy_eval/argmax/{q.stem}.png", p.argmax(0).astype(np.uint8))
        put_png(zf, f"healthy_eval/rule/{q.stem}.png", rule(p, t_sel))

    t_pool = time.time()
    pool = sorted((D / "pool").glob("*.jpg"))
    if pool_limit:
        pool = pool[:pool_limit]
    outz = pathlib.Path(OUT) / f"fold{fold_k}_pseudo.zip"
    pz = zipfile.ZipFile(outz, "w", zipfile.ZIP_STORED)
    stats = []
    i = 0
    while i < len(pool):
        chunk = pool[i:i + 16]
        imgs = [np.asarray(Image.open(q).convert("RGB")) for q in chunk]
        same = all(im.shape == imgs[0].shape for im in imgs)
        ps = predict(np.stack(imgs)) if same else np.concatenate([predict(im[None]) for im in imgs])
        for q, p in zip(chunk, ps):
            put_png(pz, f"probs/{q.stem}.png", probs_png(p))
            m = rule(p, t_sel)
            stats.append({"name": q.stem, "ratio": round(float(ratio(m)), 3)})
        i += 16
    pz.writestr("meta.json", json.dumps({"fold": fold_k, "t_sel": t_sel, "n": len(stats), "stats": stats}))
    pz.close()
    vol.commit()
    pool_sec = time.time() - t_pool
    say("pool", len(stats), "sec", round(pool_sec, 1), "ms/img", round(1000 * pool_sec / max(1, len(stats)), 1))
    summary = {"fold": fold_k, "train_steps": step, "train_sec": round(train_sec, 1),
               "loss_first100": round(float(np.mean(losses[:100])), 4), "loss_last100": round(float(np.mean(losses[-100:])), 4),
               "cal_fp_argmax": cal_fp_argmax, "cal_fp_by_t": {str(k): v for k, v in cal_fp.items()}, "t_sel": t_sel,
               "pool_n": len(stats), "pool_sec": round(pool_sec, 1),
               "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0,
               "container_sec": round(time.time() - t0, 1), "log": log}
    zf.writestr("summary.json", json.dumps(summary, indent=1))
    zf.close()
    return buf.getvalue()


@app.local_entrypoint()
def main(train_seconds: int = 600):
    t = time.time()
    outdir = HERE / "result"
    outdir.mkdir(exist_ok=True)
    for k, data in enumerate(teacher.map(range(5), kwargs={"train_seconds": train_seconds})):
        (outdir / f"fold{k}.zip").write_bytes(data)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(outdir / f"fold{k}")
            s = json.loads(z.read("summary.json"))
        print("fold", k, "t_sel", s["t_sel"], "cal_fp_argmax", s["cal_fp_argmax"], "container_sec", s["container_sec"])
    print("wall sec", round(time.time() - t, 1))

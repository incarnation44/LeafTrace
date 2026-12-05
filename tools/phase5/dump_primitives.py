"""Reference values for the numeric building blocks of the core (Rust/WASM port check).

Each block is produced by the very numpy / OpenCV / CPython call the Python core uses,
on seeded random inputs chosen to hit edge cases (ties, empty masks, equal-area
components, image borders). The Rust side reads the same blob natively and in WASM.

Usage (repository root):
    uv run python -m tools.phase5.dump_primitives --out <file.bin> [--scale 1]

Blob: b"LTP1", then sections of (u32 name_len, name, u64 payload_len, payload), all LE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

from leaftrace.core.leaf_seg import _fill_holes
from leaftrace.core.lesion_rule import _otsu_separability_eta
from leaftrace.core.qc import laplacian_variance_256

SEED = 20261205


class Blob:
    def __init__(self) -> None:
        self.parts: list[bytes] = [b"LTP1"]
        self.counts: dict[str, int] = {}

    def section(self, name: str, payload: bytes, count: int) -> None:
        nb = name.encode()
        self.parts.append(struct.pack("<I", len(nb)) + nb + struct.pack("<Q", len(payload)) + payload)
        self.counts[name] = count

    def bytes(self) -> bytes:
        return b"".join(self.parts)


def f64s(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype="<f8").tobytes()


def u32(n: int) -> bytes:
    return struct.pack("<I", n)


def tricky_floats(rng: np.random.Generator, n: int) -> np.ndarray:
    halves = (rng.integers(-2000, 2000, n // 4) + 0.5)
    scaled = rng.integers(1, 1 << 20, n // 4) * 0.05  # 0.05 * k: some land exactly on .5
    wide = rng.uniform(-1e6, 1e6, n // 4)
    tiny = rng.uniform(-1e-3, 1e-3, n - 3 * (n // 4))
    return np.concatenate([halves, scaled, wide, tiny])


def otsu_both(v: np.ndarray) -> tuple[float, float]:
    """cv2 Otsu threshold with the default backend (IPP in the pip wheels) and the generic C++ path."""
    img = v.reshape(1, -1)
    use = cv2.ipp.useIPP()
    try:
        cv2.ipp.setUseIPP(True)
        a = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        cv2.ipp.setUseIPP(False)
        b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    finally:
        cv2.ipp.setUseIPP(use)
    return float(a), float(b)


def otsu_exact_tie(v: np.ndarray) -> bool:
    """True when two different partitions reach the same between-class variance exactly
    (rational arithmetic), so the float evaluation order decides which one wins."""
    from fractions import Fraction

    h = np.bincount(v, minlength=256)
    n = int(v.size)
    total = sum(i * int(h[i]) for i in range(256))
    c = s = 0
    seen: dict[int, Fraction] = {}
    for i in range(256):
        c += int(h[i])
        s += i * int(h[i])
        if 0 < c < n:
            seen[c] = Fraction((n * s - c * total) ** 2, c * (n - c))  # partitions keyed by class-1 size
    if not seen:
        return False
    best = max(seen.values())
    return sum(1 for val in seen.values() if val == best) > 1


def build(scale: int) -> Blob:
    rng = np.random.default_rng(SEED)
    b = Blob()

    # 1. round(x) ties to even
    xs = tricky_floats(rng, 200_000 * scale)
    b.section("round_int", u32(xs.size) + f64s(xs) + np.array([round(float(x)) for x in xs], "<i8").tobytes(), xs.size)

    # 2. round(x, 6) and round(x, 4) on ratios the core produces (100 * px / leaf) and raw values
    leaf = rng.integers(1, 1 << 20, 300_000 * scale)
    px = (rng.random(leaf.size) * (leaf + 1)).astype(np.int64)
    ratios = 100.0 * px.astype(np.float64) / leaf.astype(np.float64)
    raw = rng.random(100_000 * scale)
    # decimal near-ties: (k + 0.5) / 10**nd lands within an ulp of a rounding midpoint
    ties6 = np.concatenate([(rng.integers(0, 100_000_000, 200_000 * scale) + 0.5) / 1e6, [79.8590625]])
    ties4 = (rng.integers(0, 10_000, 50_000 * scale) + 0.5) / 1e4
    ties3 = (rng.integers(0, 5_000_000, 50_000 * scale) + 0.5) / 1e3
    for nd, vals in ((6, np.concatenate([ratios, ties6])), (4, np.concatenate([raw, ties4])),
                     (3, np.concatenate([rng.uniform(0, 5000, 50_000 * scale), ties3]))):
        exp = np.array([round(float(v), nd) for v in vals])
        b.section(f"round_nd{nd}", u32(vals.size) + f64s(vals) + f64s(exp), vals.size)

    # 3. float repr
    vals = np.concatenate([ratios[:20_000], raw[:20_000], np.array([0.0, 1e16, 1e-5, 1e-4, 123456789.0, 5e-324, 1.7976931348623157e308]),
                           rng.uniform(-1e20, 1e20, 5_000), 10.0 ** rng.uniform(-30, 30, 5_000)])
    payload = bytearray(u32(vals.size))
    for v in vals:
        s = repr(float(v)).encode()
        payload += f64s(np.array([v])) + struct.pack("<H", len(s)) + s
    b.section("py_repr", bytes(payload), vals.size)

    # 4. percentile / median / var / sum on arrays of many lengths (incl. duplicates)
    payload = bytearray()
    lens = list(range(1, 40)) + [127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 4097, 65_536, 100_003]
    count = 0
    for n in lens:
        for kind in range(3):
            if kind == 0:
                a = rng.normal(0, 30, n)
            elif kind == 1:
                a = rng.integers(-5, 6, n).astype(np.float64)  # many ties
            else:
                a = rng.uniform(-180, 180, n)
            qs = (25.0, 99.0, 50.0)
            exp = [np.percentile(a, q) for q in qs] + [np.median(a), np.var(a), np.sum(a), np.mean(a)]
            payload += u32(n) + f64s(a) + f64s(np.array(exp))
            count += 1
    b.section("stats1d", u32(count) + bytes(payload), count)

    # 5. np.std(x, axis=0).sum() for (N, 3)
    payload = bytearray()
    count = 0
    for n in (16, 17, 100, 1000, 30_000, 120_001):
        x = rng.normal([50, -10, 20], [20, 5, 9], (n, 3))
        payload += u32(n) + f64s(x) + f64s(np.array([float(np.std(x, axis=0).sum())]))
        count += 1
    b.section("std_cols_sum", u32(count) + bytes(payload), count)

    # 6. Otsu threshold on uint8 data (cv2)
    payload = bytearray()
    count = 0
    for k in range(300 * scale):
        n = int(rng.integers(1, 5000))
        mode = k % 4
        if mode == 0:
            v = rng.integers(0, 256, n)
        elif mode == 1:
            v = np.concatenate([rng.normal(40, 8, n // 2), rng.normal(160, 20, n - n // 2)])
        elif mode == 2:
            v = rng.integers(0, 3, n) * int(rng.integers(1, 120))
        else:
            v = np.full(n, int(rng.integers(0, 256)))
        v = np.clip(v, 0, 255).astype(np.uint8)
        if k % 10 == 9:  # exact symmetric three-level histograms: two partitions tie exactly
            a0, d, c1, c2 = int(rng.integers(0, 80)), int(rng.integers(1, 80)), int(rng.integers(1, 1500)), int(rng.integers(1, 1500))
            v = np.array([a0] * c1 + [a0 + d] * c2 + [a0 + 2 * d] * c1, np.uint8)
            n = v.size
        thr_ipp, thr_gen = otsu_both(v)
        payload += u32(n) + v.tobytes() + f64s(np.array([thr_ipp, thr_gen, float(otsu_exact_tie(v))]))
        count += 1
    b.section("otsu_u8", u32(count) + bytes(payload), count)

    # 7. morphology: erode / dilate / open+close with ellipse kernels, incl. image borders
    payload = bytearray()
    count = 0
    for k in range(240 * scale):
        h, w = int(rng.integers(1, 48)), int(rng.integers(1, 48))
        if k % 2:
            m = (rng.random((h, w)) < rng.uniform(0.1, 0.9)).astype(np.uint8)
        else:  # sparse: a few blobs away from the borders, so empty bands above/below
            h, w = int(rng.integers(20, 80)), int(rng.integers(1, 60))
            m = np.zeros((h, w), np.uint8)
            y = int(rng.integers(0, h))
            m[y:y + int(rng.integers(1, 6)), :] = (rng.random((1, w)) < 0.5)
        ks = int((3, 5, 7, 9, 11, 13)[k % 6])
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        er = cv2.erode(m, kern)
        di = cv2.dilate(m, kern)
        oc = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, kern), cv2.MORPH_CLOSE, kern)
        payload += u32(h) + u32(w) + u32(ks) + m.tobytes() + (er > 0).astype(np.uint8).tobytes() \
            + (di > 0).astype(np.uint8).tobytes() + (oc > 0).astype(np.uint8).tobytes()
        count += 1
    b.section("morph", u32(count) + bytes(payload), count)

    # 8. connected components (8-conn): areas in OpenCV label order; equal-area blobs on purpose
    payload = bytearray()
    count = 0
    for k in range(400 * scale):
        h, w = int(rng.integers(1, 64)), int(rng.integers(1, 64))
        if k % 3 == 0:
            m = np.zeros((h, w), np.uint8)
            for _ in range(int(rng.integers(1, 12))):
                y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
                m[y:y + 2, x:x + 2] = 1  # many equal-area squares
        else:
            m = (rng.random((h, w)) < rng.uniform(0.05, 0.7)).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA].astype("<u8")
        largest = int(np.argmax(areas)) + 1 if areas.size else 0
        payload += u32(h) + u32(w) + m.tobytes() + u32(areas.size) + areas.tobytes() + u32(largest)
        count += 1
    b.section("cc8", u32(count) + bytes(payload), count)

    # 9. hole filling
    payload = bytearray()
    count = 0
    for _ in range(200 * scale):
        h, w = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        m = rng.random((h, w)) < rng.uniform(0.3, 0.95)
        payload += u32(h) + u32(w) + m.astype(np.uint8).tobytes() + _fill_holes(m).astype(np.uint8).tobytes()
        count += 1
    b.section("fill_holes", u32(count) + bytes(payload), count)

    # 10. blur measure: int-area resize to <= 256, 15-bit gray, Laplacian, variance
    payload = bytearray()
    count = 0
    for k in range(60 * scale):
        h, w = int(rng.integers(1, 600)), int(rng.integers(1, 600))
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if k % 2:
            rgb = cv2.GaussianBlur(rgb, (0, 0), float(rng.uniform(0.5, 4)))
        payload += u32(h) + u32(w) + rgb.tobytes() + f64s(np.array([laplacian_variance_256(rgb)]))
        count += 1
    b.section("lap_var", u32(count) + bytes(payload), count)

    # 11. Otsu separability eta
    payload = bytearray()
    count = 0
    for k in range(200 * scale):
        n = int(rng.integers(0, 20_000))
        v = np.abs(rng.normal(0, 10, n)) if k % 2 else rng.uniform(0, 70, n)
        if k % 7 == 0:
            v = np.round(v)  # ties
        payload += u32(n) + f64s(v) + f64s(np.array([_otsu_separability_eta(v)]))
        count += 1
    b.section("otsu_eta", u32(count) + bytes(payload), count)

    # 12. np.degrees (a plain multiply, identical on every platform)
    rad = np.concatenate([rng.uniform(-np.pi, np.pi, 200_000 * scale), rng.normal(0, 1e-3, 20_000)])
    b.section("degrees", u32(rad.size) + f64s(rad) + f64s(np.degrees(rad)), rad.size)

    # 13. (informational, platform dependent in Python itself) hue angle and hypot
    a = np.concatenate([rng.uniform(-80, 80, 400_000 * scale), rng.normal(0, 3, 100_000 * scale)])
    bb = np.concatenate([rng.uniform(-80, 80, 400_000 * scale), rng.normal(0, 3, 100_000 * scale)])
    hue = np.degrees(np.arctan2(a, np.maximum(bb, 2.0)))
    hyp = np.hypot(a, bb)
    b.section("info_hue_hypot", u32(a.size) + f64s(a) + f64s(bb) + f64s(hue) + f64s(hyp), a.size)
    return b


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=1)
    args = ap.parse_args(argv)
    blob = build(args.scale)
    data = blob.bytes()
    args.out.write_bytes(data)
    print(json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "sections": blob.counts,
                      "numpy": np.__version__, "opencv": cv2.__version__}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

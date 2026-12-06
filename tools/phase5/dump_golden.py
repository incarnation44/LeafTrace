"""Stage-by-stage golden dump of the Python core, used to check the Rust/WASM port.

Case sets:
- ``dir``: real photos from a folder (``--src``; e.g. DS-19). Files are decoded with the
  app loader (``load_image_srgb``: EXIF orientation, sRGB uint8), so the decoder itself is
  not part of the comparison; the Rust core starts from the decoded RGB. ``--start`` and
  ``--count`` select a slice of the sorted file list so large sets can be checked in batches.
  ``sources.tsv`` maps each case id to its relative path, byte size and SHA-256.
- ``ds11``: the 55 DS-11 synthetic cases (``tools.synth.ds11_golden``).
- ``ext``: extra synthetic inputs aimed at the places where a port can silently drift:
  sizes where Python ``round()`` (ties to even) differs from round-half-away
  (long side 128/320/576/640/832, short side 50 + 40k), inputs larger than the
  1024 px work size (integer area resize), noisy and shaded leaves (many distinct
  colours for the hue/chroma thresholds), and the two other leaf methods plus the
  Mahalanobis lesion mode.

Usage (repository root):
    uv run python -m tools.phase5.dump_golden --set ds11 --out <dir>
    uv run python -m tools.phase5.dump_golden --set ext --out <dir>
    uv run python -m tools.phase5.dump_golden --set dir --src <photo_dir> --out <dir> [--start 0 --count 8]

Layout per case (<out>/<case_id>/):
    00_input_rgb.u8, 01_int_area_rgb.u8, 02_lab.f64le, 03_leaf_mask.u8,
    04_mask_lo.u8 / 04_mask_mid.u8 / 04_mask_hi.u8,
    05_quantify.json, 06_qc_flags.json, 07_record.json, case.json
<out>/cases.tsv   case_id, src_h, src_w, work_h, work_w, leaf_method, profile
<out>/INDEX.json, <out>/SHA256SUMS.txt
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from leaftrace.constants import WORK_LONG_SIDE_PX
from leaftrace.core.det_lab import rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import segment_leaf
from leaftrace.core.lesion_rule import detect_lesions
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from leaftrace.core.qc import compute_qc_flags
from leaftrace.core.quantify import quantify_masks
from leaftrace.paths import assert_safe_path
from tools.synth.ds11_golden import build_ds11_cases

VOLATILE_COLS = ("result_id", "run_id", "ts_utc", "analyze_ms")
VOLATILE_EXTRA = ("decode_resize_ms",)
EXT_SEED = 20261205
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class DumpCase:
    case_id: str
    category: str
    rgb: np.ndarray
    leaf_method: str = "border_mad16"
    profile: str = "tomato_v1"  # or "maha": same file with lesion_mode="mahalanobis"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jbytes(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _mask_bytes(mask: np.ndarray) -> bytes:
    return np.ascontiguousarray(mask, dtype=np.uint8).tobytes()


def stable_record(record: dict[str, object]) -> dict[str, object]:
    """32-column record with run-dependent columns nulled."""
    out = dict(record)
    for col in VOLATILE_COLS:
        out[col] = None
    extra = json.loads(str(out["extra_json"]))
    for key in VOLATILE_EXTRA:
        extra.pop(key, None)
    out["extra_json"] = extra
    return out


def ds11_cases() -> list[DumpCase]:
    return [DumpCase(c.case_id, c.category, c.rgb) for c in build_ds11_cases()]


def _shade_and_noise(rgb: np.ndarray, rng: np.random.Generator, sigma: float, tilt: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    gain = 1.0 + tilt * ((xx / max(w - 1, 1)) - 0.5) + 0.5 * tilt * ((yy / max(h - 1, 1)) - 0.5)
    out = rgb.astype(np.float64) * gain[..., None] + rng.normal(0.0, sigma, rgb.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def ext_cases() -> list[DumpCase]:
    rng = np.random.default_rng(EXT_SEED)
    bases = [c for c in build_ds11_cases() if c.category == "base"]
    sizes = [  # (width, height)
        (320, 240), (240, 320), (576, 432), (640, 480), (128, 96), (832, 624),
        (200, 50), (120, 90), (170, 130), (250, 210), (330, 290),
    ]
    out: list[DumpCase] = []
    for b in bases:
        for w, h in sizes:
            img = cv2.resize(b.rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            out.append(DumpCase(f"ext_{b.case_id}_{w}x{h}", "resize", img))
    # shaded + noisy leaves at round-sensitive sizes
    for b in bases:
        for w, h, sigma, tilt in ((320, 256, 3.0, 0.25), (640, 512, 6.0, -0.3), (576, 410, 2.0, 0.15)):
            img = cv2.resize(b.rgb, (w, h), interpolation=cv2.INTER_CUBIC)
            out.append(DumpCase(f"ext_{b.case_id}_{w}x{h}_shade", "shade_noise", _shade_and_noise(img, rng, sigma, tilt)))
    # larger than the work size: integer area resize on the way in
    for b, (w, h) in zip(bases[1:6], ((1500, 1125), (1125, 1500), (2048, 1536), (1030, 1031), (1600, 900)), strict=True):
        img = cv2.resize(b.rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        out.append(DumpCase(f"ext_{b.case_id}_{w}x{h}_big", "big", _shade_and_noise(img, rng, 2.0, 0.1)))
    # pure noise and gradients (Otsu, ties, empty masks)
    for k in range(6):
        h, w = int(rng.integers(64, 400)), int(rng.integers(64, 400))
        out.append(DumpCase(f"ext_noise_{k:02d}_{w}x{h}", "noise", rng.integers(0, 256, (h, w, 3), dtype=np.uint8)))
    for k in range(4):
        h, w = 256, 192 + 64 * k
        yy, xx = np.mgrid[:h, :w]
        g = np.stack([(xx * 255 // max(w - 1, 1)), (yy * 255 // (h - 1)), ((xx + yy) * 127 // (w + h))], -1)
        out.append(DumpCase(f"ext_gradient_{k:02d}_{w}x{h}", "gradient", g.astype(np.uint8)))
    # other leaf methods and the Mahalanobis lesion mode on a subset
    for b in bases[:8]:
        img = _shade_and_noise(cv2.resize(b.rgb, (320, 320), interpolation=cv2.INTER_LINEAR), rng, 2.5, 0.2)
        out.append(DumpCase(f"ext_{b.case_id}_exg", "method", img, leaf_method="exg_exr"))
        out.append(DumpCase(f"ext_{b.case_id}_otsu", "method", img, leaf_method="lab_chroma_otsu"))
        out.append(DumpCase(f"ext_{b.case_id}_maha", "method", img, profile="maha"))
    return out


def list_photos(src: Path) -> list[Path]:
    """Image files under ``src`` in a platform-independent order (POSIX relative path)."""
    files = [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in PHOTO_EXTS]
    return sorted(files, key=lambda p: p.relative_to(src).as_posix())


def dir_cases(src: Path, start: int = 0, count: int | None = None) -> tuple[list[DumpCase], list[dict[str, object]]]:
    assert_safe_path(src)
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    if count is not None and count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    files = list_photos(src)
    end = len(files) if count is None else min(len(files), start + count)
    cases: list[DumpCase] = []
    sources: list[dict[str, object]] = []
    for i in range(start, end):
        f = files[i]
        rel = f.relative_to(src).as_posix()
        img = load_image_srgb(f, rel_display_path=rel)
        cid = f"photo_{i:04d}"
        category = rel.split("/")[0] if "/" in rel else "root"
        cases.append(DumpCase(cid, category, img.rgb))
        sources.append({"case_id": cid, "relpath": rel, "bytes": f.stat().st_size, "sha256": img.file_sha256,
                        "w": img.image_w, "h": img.image_h, "exif_orientation": img.exif_orientation})
    return cases, sources


def dump_case(case: DumpCase, profiles: dict[str, object], out_dir: Path) -> dict[str, object]:
    cid = case.case_id
    profile = profiles[case.profile]
    rgb = np.ascontiguousarray(case.rgb, dtype=np.uint8)
    cdir = out_dir / cid
    cdir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}

    def put(name: str, data: bytes, dtype: str, shape: tuple[int, ...]) -> None:
        (cdir / name).write_bytes(data)
        files[name] = {"sha256": _sha(data), "dtype": dtype, "shape": list(shape)}

    src_h, src_w = rgb.shape[:2]
    put("00_input_rgb.u8", rgb.tobytes(), "uint8", rgb.shape)
    tw, th = work_size(src_w, src_h, limit=WORK_LONG_SIDE_PX)
    work = resize_area_int(rgb, tw, th) if (tw, th) != (src_w, src_h) else rgb
    put("01_int_area_rgb.u8", work.tobytes(), "uint8", work.shape)
    lab = rgb_to_lab(work)
    put("02_lab.f64le", np.ascontiguousarray(lab, dtype="<f8").tobytes(), "float64le", lab.shape)
    leaf = segment_leaf(work, lab, method=case.leaf_method)
    put("03_leaf_mask.u8", _mask_bytes(leaf.mask), "uint8_01", leaf.mask.shape)
    les = detect_lesions(lab, leaf.mask, profile)
    for tier, mask in (("lo", les.mask_lo), ("mid", les.mask_mid), ("hi", les.mask_hi)):
        put(f"04_mask_{tier}.u8", _mask_bytes(mask), "uint8_01", mask.shape)
    quant = quantify_masks(leaf.mask, les.mask_lo, les.mask_mid, les.mask_hi)
    quant_obj = {k: getattr(quant, k) for k in (
        "status", "leaf_px", "lesion_px", "ratio_pct", "ratio_lo", "ratio_hi", "lesion_count", "grade", "grade_ambig")}
    put("05_quantify.json", _jbytes(quant_obj), "json", ())
    flags = compute_qc_flags(work, lab, leaf, les, quant, profile)
    put("06_qc_flags.json", _jbytes(list(flags)), "json", ())
    res = analyze_rgb_array(rgb, profile, file_path=f"synth://{cid}.png", sample_id=cid,
                            run_id="golden", leaf_method=case.leaf_method)
    record = stable_record(res.to_record_dict())
    put("07_record.json", _jbytes(record), "json", ())
    consistent = (
        record["leaf_px"] == quant.leaf_px
        and record["lesion_px"] == quant.lesion_px
        and record["status"] == quant.status
        and record["qc_flags"] == ",".join(flags)
        and (record["work_w"], record["work_h"]) == (tw, th)
    )
    meta = {
        "case_id": cid,
        "category": case.category,
        "leaf_method": case.leaf_method,
        "profile": case.profile,
        "src_hw": [src_h, src_w],
        "work_hw": [th, tw],
        "leaf": {"method_used": leaf.method_used, "multi_leaf_count": leaf.multi_leaf_count,
                 "fallback_used": leaf.fallback_used},
        "lesion": {"specular_ratio": les.specular_ratio, "specular_ratio_hex": float(les.specular_ratio).hex(),
                   "otsu_eta": les.otsu_eta, "otsu_eta_hex": float(les.otsu_eta).hex(),
                   "gate_zeroed": les.gate_zeroed},
        "record_consistent_with_stages": bool(consistent),
        "files": files,
    }
    meta_bytes = _jbytes(meta)
    (cdir / "case.json").write_bytes(meta_bytes)
    return {"case_id": cid, "src_hw": [src_h, src_w], "work_hw": [th, tw], "leaf_method": case.leaf_method,
            "profile": case.profile, "files": files, "case_json_sha256": _sha(meta_bytes),
            "consistent": bool(consistent)}


def run_dump(case_set: str, out_dir: Path, src: Path | None = None, start: int = 0,
             count: int | None = None) -> dict[str, object]:
    assert_safe_path(out_dir)
    if src is not None:
        assert_safe_path(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = load_profile()
    profiles = {"tomato_v1": base, "maha": dataclasses.replace(base, lesion_mode="mahalanobis")}
    if case_set == "dir":
        if src is None:
            raise SystemExit("--set dir needs --src")
        cases, sources = dir_cases(src, start, count)
        cols = ("case_id", "relpath", "bytes", "sha256", "w", "h", "exif_orientation")
        (out_dir / "sources.tsv").write_text(
            "\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in sources),
            encoding="utf-8", newline="\n")
    else:
        cases = ds11_cases() if case_set == "ds11" else ext_cases()
    rows = [dump_case(c, profiles, out_dir) for c in cases]
    ext_cols = case_set != "ds11"
    head = "case_id\tsrc_h\tsrc_w\twork_h\twork_w" + ("\tleaf_method\tprofile" if ext_cols else "") + "\n"
    tsv = head + "".join(
        f"{r['case_id']}\t{r['src_hw'][0]}\t{r['src_hw'][1]}\t{r['work_hw'][0]}\t{r['work_hw'][1]}"
        + (f"\t{r['leaf_method']}\t{r['profile']}" if ext_cols else "") + "\n"
        for r in rows
    )
    (out_dir / "cases.tsv").write_text(tsv, encoding="utf-8", newline="\n")
    lines = []
    for r in rows:
        for name, info in sorted(r["files"].items()):
            lines.append(f"{info['sha256']}  {r['case_id']}/{name}")
        lines.append(f"{r['case_json_sha256']}  {r['case_id']}/case.json")
    lines.append(f"{_sha(tsv.encode())}  cases.tsv")
    index = {
        "case_set": case_set,
        "n_cases": len(rows),
        "n_files": len(lines),
        "aggregate_sha256": _sha(("\n".join(lines) + "\n").encode()),
        "params_hash": base.params_hash,
        "env": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                "platform": f"{platform.system()} {platform.machine()}"},
        "all_records_consistent": all(r["consistent"] for r in rows),
    }
    (out_dir / "INDEX.json").write_bytes(_jbytes(index))
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("ds11", "ext", "dir"), default="ds11")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, help="photo folder for --set dir")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int)
    args = ap.parse_args(argv)
    index = run_dump(args.set, args.out, args.src, args.start, args.count)
    print(json.dumps(index, indent=2))
    return 0 if index["all_records_consistent"] else 1


if __name__ == "__main__":
    sys.exit(main())

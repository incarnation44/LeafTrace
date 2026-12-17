r"""저장소에 든 샘플(모델·WASM·사진)로 계측이 기대값대로 나오는지 점검한다.

사용법(저장소 루트):
    uv run python tools/sample_check.py            # 점검만
    uv run python tools/sample_check.py --out-csv sample_results.csv

학습이나 원본 데이터 없이 동작한다. 사진은 samples/photos, samples/batch에 있고,
기대값은 samples/expected.json에 있다. 끝에 PASS/FAIL을 출력하고 실패가 있으면 1로 끝난다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
TOL_PP = 0.1  # 면적비 허용 오차(퍼센트포인트)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sums() -> list[str]:
    errors = []
    for line in (SAMPLES / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        p = SAMPLES / rel.lstrip("*")
        if not p.is_file():
            errors.append(f"없음: samples/{rel}")
        elif sha256_of(p) != digest:
            errors.append(f"해시 다름: samples/{rel}")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out-csv", type=Path, default=None, help="결과를 32열 CSV로도 저장"
    )
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    from leaftrace.record.csv_io import write_csv
    from leaftrace.unet.ort_runner import UnetOnnxRunner

    ok = True
    sum_errors = check_sums()
    print(f"[1/2] 샘플 파일 해시: {'PASS' if not sum_errors else 'FAIL'}")
    for e in sum_errors:
        print("   ", e)
    ok &= not sum_errors

    expected = json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))
    model = SAMPLES / expected["model"]
    runner = UnetOnnxRunner(model)
    if runner.model_sha != expected["model_sha256"]:
        print(f"모델 해시가 기대값과 다릅니다: {runner.model_sha16}")
        return 1

    print(f"[2/2] U-Net 계측 (모델 {runner.model_sha16}, 허용 오차 {TOL_PP}pp)")
    print(f"    {'파일':<34}{'면적비':>8}{'기대':>8}  구간  품질 플래그")
    results = []
    fails = 0
    for item in expected["photos"]:
        path = SAMPLES / item["file"]
        res = runner.analyze_image(
            path, display_path=f"samples/{item['file']}", condition="sample"
        )
        results.append(res)
        ratio = None if res.ratio_pct is None else round(float(res.ratio_pct), 1)
        good = (
            res.status == "ok"
            and ratio is not None
            and abs(ratio - item["ratio_pct"]) <= TOL_PP
            and res.grade == item["grade"]
            and sorted(res.qc_flags) == sorted(item["qc_flags"])
        )
        fails += not good
        flags = ",".join(res.qc_flags) or "-"
        mark = "PASS" if good else "FAIL"
        print(
            f"    {item['file']:<34}{ratio!s:>7}%{item['ratio_pct']:>7}%  {res.grade or '-':<4}  {flags}  {mark}"
        )
    ok &= fails == 0

    if args.out_csv is not None:
        write_csv(args.out_csv, [r.to_record_dict() for r in results])
        print(f"    CSV 저장: {args.out_csv}")

    print(
        f"결과: {'PASS' if ok else 'FAIL'} ({len(results) - fails}/{len(results)}장 일치)"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

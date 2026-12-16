"""Batch and single-image CLI with clean JSON stdout and stderr diagnostics."""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from leaftrace import DISCLAIMER_CODE, __version__
from leaftrace.core.leaf_seg import LEAF_METHODS
from leaftrace.core.pipeline import analyze_image, load_profile
from leaftrace.paths import assert_safe_path, is_sealed_path
from leaftrace.record.csv_io import write_csv
from leaftrace.record.sqlite_io import insert_results

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_inputs(target: Path) -> list[tuple[Path, str]]:
    assert_safe_path(target)
    if target.is_file():
        return [(target, target.name)]
    if target.is_dir():
        files: list[tuple[Path, str]] = []
        for root, dirs, names in os.walk(target):
            root_path = Path(root)
            for name in list(dirs):
                candidate = root_path / name
                if is_sealed_path(candidate):
                    raise PermissionError(f"Access to sealed path is forbidden: {candidate}")
            dirs.sort()
            for name in sorted(names):
                candidate = root_path / name
                if candidate.suffix.lower() in IMAGE_SUFFIXES and candidate.is_file():
                    assert_safe_path(candidate)
                    files.append((candidate, candidate.relative_to(target).as_posix()))
        return files
    raise FileNotFoundError(f"Input path does not exist: {target}")


def build_parser() -> argparse.ArgumentParser:
    """Create top-level CLI parser for LeafTrace."""
    parser = argparse.ArgumentParser(prog="leaftrace", description="LeafTrace CLI")
    sub = parser.add_subparsers(dest="command")

    analyze_p = sub.add_parser("analyze", help="Analyze image file or directory")
    analyze_p.add_argument("input", type=Path, help="Input image file or directory")
    analyze_p.add_argument("--profile", type=Path, default=None, help="Rule profile JSON path")
    analyze_p.add_argument("--leaf-method", choices=LEAF_METHODS, default="border_mad16")
    analyze_p.add_argument("--condition", default="default", help="Imaging condition label")
    analyze_p.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV path")
    analyze_p.add_argument("--out-db", type=Path, default=None, help="Optional output SQLite DB path")
    analyze_p.add_argument(
        "--spreadsheet-safe",
        action="store_true",
        help="Neutralize leading =,+,-,@ characters when writing CSV",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute LeafTrace CLI and emit JSON to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        print(json.dumps({"name": "leaftrace", "version": __version__, "disclaimer_code": DISCLAIMER_CODE}))
        return 0

    if args.command == "analyze":
        try:
            pairs = _collect_inputs(args.input)
        except (FileNotFoundError, PermissionError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if not pairs:
            print(f"No image files found under {args.input}", file=sys.stderr)
            return 2

        profile = load_profile(args.profile)
        run_id = uuid.uuid4().hex[:12]
        try:
            records = [
                analyze_image(
                    path,
                    profile,
                    display_path=rel,
                    sample_id=path.stem,
                    condition=args.condition,
                    leaf_method=args.leaf_method,
                    run_id=run_id,
                ).to_record_dict()
                for path, rel in pairs
            ]
        except PermissionError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.out_csv is not None:
            write_csv(args.out_csv, records, spreadsheet_safe=args.spreadsheet_safe)
        if args.out_db is not None:
            insert_results(args.out_db, records)

        print(json.dumps({"run_id": run_id, "count": len(records), "results": records}, ensure_ascii=False))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

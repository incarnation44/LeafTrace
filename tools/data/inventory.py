"""원본 점검: uv run python tools/data/inventory.py <폴더> <결과.csv>"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_ERRORS = (
    OSError,
    ValueError,
    SyntaxError,
    UnidentifiedImageError,
    Image.DecompressionBombError,
)


def run_inventory(root: str | Path, out_csv: str | Path) -> dict[str, int]:
    """Scan image files under root and record integrity, dimensions, and exact SHA-256 duplicates."""
    root_path = Path(root)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen: dict[str, str] = {}
    bad = 0
    dup = 0
    total = 0

    with out_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["relpath", "class", "bytes", "sha256", "w", "h", "status", "dup_of"])
        for path in sorted(root_path.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            total += 1
            rel = path.relative_to(root_path).as_posix()
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            width: int | str = ""
            height: int | str = ""
            status = "ok"
            try:
                with Image.open(path) as img:
                    width, height = img.size
                    img.load()
            except IMAGE_ERRORS as exc:
                status = f"bad:{type(exc).__name__}"
                bad += 1

            first = seen.setdefault(sha, rel)
            dup_of = "" if first == rel else first
            if dup_of:
                dup += 1
            writer.writerow([rel, path.parent.name, len(raw), sha, width, height, status, dup_of])

    return {"images": total, "bad": bad, "exact_dup": dup}


def main(argv: list[str]) -> int:
    """Run inventory CLI with <root_dir> <out_csv>."""
    if len(argv) != 3:
        print("Usage: uv run python tools/data/inventory.py <root_dir> <out_csv>", file=sys.stderr)
        return 2
    stats = run_inventory(argv[1], argv[2])
    print(f"images={stats['images']} bad={stats['bad']} exact_dup={stats['exact_dup']} -> {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

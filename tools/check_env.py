r"""E-01 환경 점검: uv run python tools/check_env.py (Windows·WSL 공통)"""
import importlib.metadata as md
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

rows: list[dict[str, str]] = []


def rec(name: str, ok: bool, detail: object = "", need: bool = True) -> None:
    status = "PASS" if ok else ("FAIL" if need else "WARN")
    rows.append({"name": name, "status": status, "detail": str(detail)})


def find_tool(tool: str) -> str | None:
    found = shutil.which(tool)
    if found is not None or tool != "7z":
        return found
    default_7z = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip" / "7z.exe"
    return str(default_7z) if default_7z.is_file() else None


rec("python 3.12", sys.version_info[:2] == (3, 12), platform.python_version())
for pkg in ("numpy", "opencv-python-headless", "pillow", "PySide6", "onnxruntime"):
    try:
        rec(pkg, True, md.version(pkg))
    except md.PackageNotFoundError:
        rec(pkg, False, "미설치")

names = {(d.metadata["Name"] or "").lower() for d in md.distributions()}
cvs = sorted(n for n in names if n.startswith("opencv-"))
rec("opencv 하나만", cvs == ["opencv-python-headless"], cvs)

for tool in ("uv", "git", "7z", "node", "cargo", "wasm-pack"):
    found = find_tool(tool)
    rec("도구 " + tool, found is not None, found, need=tool in ("uv", "git"))

try:
    import cv2
    import numpy as np

    a = np.arange(3 * 32 * 40, dtype=np.uint32).reshape(32, 40, 3).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "한글 경로.png")
        cv2.imencode(".png", a)[1].tofile(p)
        back = cv2.imdecode(np.fromfile(p, np.uint8), 1)
        rec("한글 경로 PNG 왕복", bool((back == a).all()))

        db = os.path.join(d, "t.db")
        c = sqlite3.connect(db)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("create table t(x)")
        c.execute("insert into t values(1)")
        c.commit()
        c.close()

        c = sqlite3.connect(db)
        rec("SQLite 재열기", c.execute("select x from t").fetchone() == (1,), sqlite3.sqlite_version)
        c.close()
except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error) as e:
    rec("이미지·DB 왕복", False, repr(e))

try:
    import onnxruntime as ort

    rec("ORT CPU", "CPUExecutionProvider" in ort.get_available_providers())
except (ImportError, OSError, RuntimeError) as e:
    rec("ORT CPU", False, repr(e))

env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
qt = subprocess.run(
    [sys.executable, "-c", "from PySide6.QtWidgets import QApplication as A; A([])"],
    check=False,
    env=env,
    capture_output=True,
    text=True,
)
rec("Qt 기동(offscreen)", qt.returncode == 0, qt.stderr.strip()[-200:])

for r in rows:
    print(f"[{r['status']}] {r['name']}: {r['detail']}")

out = Path(os.environ.get("LEAFTRACE_WORK", ".")) / f"e01_{platform.node()}.json"
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
sys.exit(any(r["status"] == "FAIL" for r in rows))

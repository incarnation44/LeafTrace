"""Photo-folder case set of the Phase 5 golden dump (used for the DS-19 Rust/WASM parity run)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from tools.phase5.dump_golden import dir_cases, list_photos, run_dump


def _photo(path: Path, w: int, h: int, seed: int, orientation: int = 1) -> None:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    if orientation != 1:
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, exif=exif)
    else:
        img.save(path)


def test_list_photos_sorted_by_posix_relpath(tmp_path: Path) -> None:
    _photo(tmp_path / "b" / "x.png", 64, 48, 1)
    _photo(tmp_path / "a" / "z.PNG", 64, 48, 2)
    (tmp_path / "a" / "notes.txt").write_text("skip", encoding="utf-8")
    rel = [p.relative_to(tmp_path).as_posix() for p in list_photos(tmp_path)]
    assert rel == ["a/z.PNG", "b/x.png"]


def test_dir_cases_apply_exif_and_slice(tmp_path: Path) -> None:
    _photo(tmp_path / "c1" / "a.png", 96, 72, 3)
    _photo(tmp_path / "c1" / "b.jpg", 96, 72, 4, orientation=6)
    _photo(tmp_path / "c2" / "c.png", 88, 66, 5)
    cases, sources = dir_cases(tmp_path, start=1, count=1)
    assert [c.case_id for c in cases] == ["photo_0001"]
    assert cases[0].category == "c1"
    assert cases[0].rgb.shape == (96, 72, 3)  # rotated by EXIF orientation 6
    assert sources[0]["relpath"] == "c1/b.jpg" and sources[0]["exif_orientation"] == 6


def test_run_dump_dir_writes_sources(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _photo(src / "k" / "a.png", 96, 72, 6)
    out = tmp_path / "out"
    index = run_dump("dir", out, src)
    assert index["n_cases"] == 1 and index["all_records_consistent"]
    lines = (out / "sources.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t")[:4] == ["case_id", "relpath", "bytes", "sha256"]
    assert lines[1].startswith("photo_0000\tk/a.png\t")
    assert (out / "photo_0000" / "07_record.json").exists()


def test_dir_cases_reject_negative_slice(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError, match="start"):
        dir_cases(tmp_path, start=-1)
    with pytest.raises(ValueError, match="count"):
        dir_cases(tmp_path, start=0, count=-1)


def test_photo_parity_batch_must_be_positive(tmp_path: Path) -> None:
    import pytest

    from tools.phase5.run_photo_parity import main

    with pytest.raises(SystemExit, match="--batch"):
        main(["--src", str(tmp_path), "--work", str(tmp_path / "w"), "--batch", "0"])


def test_photo_parity_dump_index_keeps_inconsistent_batches(tmp_path: Path) -> None:
    """Exit 1 (a Python record is inconsistent) is recorded; a crash still stops the run."""
    import json
    import subprocess

    import pytest

    from tools.phase5.run_photo_parity import dump_index

    (tmp_path / "INDEX.json").write_text(json.dumps({"all_records_consistent": False}), encoding="utf-8")
    res = subprocess.CompletedProcess([], 1, "", "")
    assert dump_index(tmp_path, res)["all_records_consistent"] is False
    with pytest.raises(SystemExit, match="golden dump failed"):
        dump_index(tmp_path, subprocess.CompletedProcess([], 2, "", "boom"))
    with pytest.raises(SystemExit, match="golden dump failed"):
        dump_index(tmp_path / "missing", subprocess.CompletedProcess([], 0, "", ""))


def test_dump_tools_refuse_sealed_paths(tmp_path: Path) -> None:
    import pytest

    sealed = tmp_path / "LeafTrace_sealed"
    sealed.mkdir()
    with pytest.raises(PermissionError):
        dir_cases(sealed)
    with pytest.raises(PermissionError):
        run_dump("ds11", sealed / "out")


def test_photo_parity_rejects_missing_wasm(tmp_path: Path) -> None:
    import pytest

    from tools.phase5.run_photo_parity import main

    with pytest.raises(SystemExit, match="WASM file not found"):
        main(["--src", str(tmp_path), "--work", str(tmp_path / "w"), "--targets", "wasm",
              "--wasm", str(tmp_path / "missing.wasm")])


def test_photo_parity_refuses_sealed_src(tmp_path: Path) -> None:
    import pytest

    from tools.phase5.run_photo_parity import main

    sealed = tmp_path / "LeafTrace_sealed"
    sealed.mkdir()
    with pytest.raises(PermissionError):
        main(["--src", str(sealed), "--work", str(tmp_path / "w"), "--targets", "native"])


def test_port_checks_refuse_sealed_work(tmp_path: Path) -> None:
    import pytest

    from tools.phase5.run_port_checks import main

    with pytest.raises(PermissionError):
        main(["--work", str(tmp_path / "LeafTrace_sealed" / "w")])


def test_port_checks_run_decodes_utf8() -> None:
    import sys

    from tools.phase5.run_port_checks import run

    res = run([sys.executable, "-c", "import sys; sys.stdout.buffer.write('잎 병반'.encode('utf-8'))"])
    assert res.stdout == "잎 병반"

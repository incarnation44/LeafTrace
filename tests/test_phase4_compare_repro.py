"""Reproducibility of the same-10 comparison table and the moved A1-A3 scripts."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.phase4 import exp_a1_a2, exp_a3
from tools.phase4 import intra_rater_compare as irc

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = REPO_ROOT / "docs" / "evidence"
INTRA_REPORT = EVIDENCE / "phase1" / "2026-12-04_intra_rater_48h" / "intra_rater_report.json"
GATE_C_REPORTS = {
    "unet_v1 (val_dice ep44)": EVIDENCE / "phase4/2026-12-04_unet_v1/local/gate_c_report.json",
    "unet_b1 (val_dice ep34)": (
        EVIDENCE / "phase4/2026-12-04_unet_b1/local/gate_c_report_best_val_dice.json"
    ),
    "unet_b1 (real_dice ep14)": EVIDENCE / "phase4/2026-12-04_unet_b1/local/gate_c_report.json",
}


def _reference() -> dict:
    return json.loads(INTRA_REPORT.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Checked-in file maps agree with the published evidence
# ---------------------------------------------------------------------------


def test_pairs_csv_matches_published_items() -> None:
    pairs = irc.read_pairs(irc.DEFAULT_PAIRS_CSV)
    items = _reference()["items"]
    assert len(pairs) == len(items) == 10
    for row, item in zip(pairs, items, strict=True):
        assert row["relabel_name"] == item["relabel_name"]
        assert row["val_name"] == item["val_name"]
        assert row["class"] == item["class"]
        assert row["image_sha256"][:16] == item["sha256_16"]
        assert row["round1_image"] == f"03_ds17_val_20/images/{row['val_name']}"
        assert row["round1_mask"].startswith("03_ds17_val_20/masks/")
        assert row["round2_mask"].startswith("04_ds17_relabel_10_48h/masks/")
        for key in ("image_sha256", "round1_mask_sha256", "round2_mask_sha256"):
            assert len(row[key]) == 64 and int(row[key], 16) >= 0


def test_models_csv_matches_recorded_model_hashes() -> None:
    models = irc.read_models(irc.DEFAULT_MODELS_CSV)
    methods = [m["method"] for m in models]
    published = [r["method"] for r in _reference()["same10_comparison"]]
    assert methods == [m for m in published if m.startswith("unet_")]

    recorded = {}
    for path in GATE_C_REPORTS.values():
        report = json.loads(path.read_text(encoding="utf-8"))
        recorded[path] = report["model"]["sha256"]
    for spec in models:
        assert recorded[GATE_C_REPORTS[spec["method"]]] == spec["sha256"]
        assert spec["model_relpath"].startswith("phase4/") and spec["model_relpath"].endswith(".onnx")


@pytest.mark.parametrize("method", list(GATE_C_REPORTS))
def test_unet_rows_follow_from_gate_c_per_case(method: str) -> None:
    """The U-Net rows are the Gate C per-case numbers restricted to the same 10 images."""
    report = json.loads(GATE_C_REPORTS[method].read_text(encoding="utf-8"))
    by_key = {c["key"]: c for c in report["unet"]["per_case"]}
    cases = []
    for row in irc.read_pairs(irc.DEFAULT_PAIRS_CSV):
        c = by_key[row["val_name"]]
        cases.append(
            {
                "leaf_dice": c["leaf_dice"],
                "lesion_dice": c["lesion_dice_auto_leaf"],
                "ratio_abs_err_pp": c["ratio_abs_err_pp"],
                "pred_ratio_pct": c["pred_ratio_pct"] or 0.0,
                "gt_ratio_pct": c["gt_ratio_pct"],
            }
        )
    got = irc.summarize_cases(method, cases)
    want = {r["method"]: r for r in _reference()["same10_comparison"]}[method]
    # per-case values in Gate C are already rounded to 4 digits, so allow 1e-3.
    for key in irc.SUMMARY_DIGITS:
        assert got[key] == pytest.approx(want[key], abs=1e-3), key


def test_human_summary_follows_from_published_items() -> None:
    ref = _reference()
    items = ref["items"]
    top, row = irc.human_block(items)
    for key in ("mean_leaf_dice", "mean_lesion_dice", "median_lesion_dice", "ratio_mae_pp"):
        assert top[key] == pytest.approx(ref[key], abs=1e-3)
        assert row[key] == pytest.approx(ref["same10_comparison"][0][key], abs=1e-3)
    assert top["ratio_max_diff_pp"] == pytest.approx(ref["ratio_max_diff_pp"], abs=0.01)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _mask(shape: tuple[int, int], leaf: tuple[slice, slice], lesion: tuple[slice, slice]):
    m = np.zeros(shape, dtype=np.uint8)
    m[leaf] = 1
    m[lesion] = 2
    return m


def test_human_item_values() -> None:
    m1 = _mask((20, 20), (slice(0, 10), slice(0, 10)), (slice(0, 5), slice(0, 5)))
    m2 = _mask((20, 20), (slice(0, 10), slice(0, 10)), (slice(0, 5), slice(0, 10)))
    row = {
        "relabel_name": "a.JPG",
        "val_name": "b.JPG",
        "class": "c",
        "image_sha256": "f" * 64,
    }
    item = irc.human_item(row, m1, m2)
    assert item["leaf_dice"] == 1.0
    assert item["lesion_dice"] == pytest.approx(2 * 25 / (25 + 50))
    assert item["ratio1_pct"] == pytest.approx(25.0)
    assert item["ratio2_pct"] == pytest.approx(50.0)
    assert item["signed_diff_pp"] == pytest.approx(25.0)
    assert item["sha256_16"] == "f" * 16


def test_human_item_rejects_shape_mismatch() -> None:
    row = {"relabel_name": "a", "val_name": "b", "class": "c", "image_sha256": "0" * 64}
    with pytest.raises(ValueError, match="shapes differ"):
        irc.human_item(row, np.zeros((4, 4), np.uint8), np.zeros((4, 5), np.uint8))


def test_summarize_rounding_and_median() -> None:
    row = irc.summarize("m", [1.0, 0.5], [0.2, 0.4, 0.9], [1.234, 2.0], [1, 2, 3], [1, 2, 3])
    assert row["n"] == 3
    assert row["mean_leaf_dice"] == 0.75
    assert row["median_lesion_dice"] == 0.4
    assert row["mean_lesion_dice"] == pytest.approx(statistics.fmean([0.2, 0.4, 0.9]), abs=1e-4)
    assert row["ratio_mae_pp"] == 1.62
    assert row["ratio_ccc"] == 1.0


def test_compare_to_reference_reports_each_difference() -> None:
    ref = _reference()
    same = json.loads(json.dumps(ref))
    assert irc.compare_to_reference(same, ref) == []

    changed = json.loads(json.dumps(ref))
    changed["same10_comparison"][1]["ratio_mae_pp"] = 9.99
    changed["items"][0]["lesion_dice"] = 0.1
    diffs = irc.compare_to_reference(changed, ref)
    assert len(diffs) == 2
    assert any("python_rule" in d and "ratio_mae_pp" in d for d in diffs)
    assert any("01_Bacterial_spot.JPG" in d and "lesion_dice" in d for d in diffs)


def test_assert_not_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEAFTRACE_SEALED", str(tmp_path / "vault"))
    irc.assert_not_sealed(tmp_path / "phase1" / "gimp_labeling" / "04_ds17_relabel_10_48h")
    for bad in (
        tmp_path / "LeafTrace_sealed" / "x.png",
        tmp_path / "test_manifest_pending_seal.csv",
        tmp_path / "vault" / "a.png",
    ):
        with pytest.raises(PermissionError):
            irc.assert_not_sealed(bad)


# ---------------------------------------------------------------------------
# End to end on a synthetic work folder
# ---------------------------------------------------------------------------


def _leaf_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((96, 128, 3), 235, dtype=np.uint8)
    yy, xx = np.mgrid[:96, :128]
    leaf = ((yy - 48) / 38.0) ** 2 + ((xx - 64) / 54.0) ** 2 <= 1.0
    img[leaf] = (60, 140, 50)
    spot = ((yy - 40) / 9.0) ** 2 + ((xx - 70) / 11.0) ** 2 <= 1.0
    img[spot] = (120, 85, 40)
    noise = rng.integers(-6, 7, size=img.shape)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _label(shift: int) -> np.ndarray:
    yy, xx = np.mgrid[:96, :128]
    out = np.zeros((96, 128), dtype=np.uint8)
    out[((yy - 48) / 38.0) ** 2 + ((xx - 64) / 54.0) ** 2 <= 1.0] = 128
    out[((yy - 40) / 9.0) ** 2 + ((xx - 70 - shift) / 11.0) ** 2 <= 1.0] = 255
    return out


def _make_work(tmp_path: Path) -> tuple[Path, Path]:
    labels = tmp_path / "work" / "phase1" / "gimp_labeling"
    v_img = labels / "03_ds17_val_20" / "images"
    v_msk = labels / "03_ds17_val_20" / "masks"
    r_msk = labels / "04_ds17_relabel_10_48h" / "masks"
    for d in (v_img, v_msk, r_msk):
        d.mkdir(parents=True)
    rows = []
    for i in range(3):
        name = f"{i + 1:02d}_Leaf"
        Image.fromarray(_leaf_image(i)).save(v_img / f"{name}.png")
        Image.fromarray(_label(0)).save(v_msk / f"{name}.png")
        Image.fromarray(_label(2 * i)).save(r_msk / f"{name}.png")
        rows.append(
            {
                "relabel_name": f"{name}.JPG",
                "val_name": f"{name}.JPG",
                "class": "Tomato___Synthetic",
                "leaf_id": f"leaf{i}",
                "image_sha256": _sha(v_img / f"{name}.png"),
                "round1_image": f"03_ds17_val_20/images/{name}.png",
                "round1_mask": f"03_ds17_val_20/masks/{name}.png",
                "round1_mask_sha256": _sha(v_msk / f"{name}.png"),
                "round2_mask": f"04_ds17_relabel_10_48h/masks/{name}.png",
                "round2_mask_sha256": _sha(r_msk / f"{name}.png"),
            }
        )
    pairs = tmp_path / "pairs.csv"
    with pairs.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path / "work", pairs


def test_main_end_to_end_and_reference_check(tmp_path: Path) -> None:
    work, pairs = _make_work(tmp_path)
    out = tmp_path / "out" / "report.json"
    base = ["--work", str(work), "--pairs-csv", str(pairs), "--skip-unet", "--out-json", str(out)]

    assert irc.main([*base, "--reference", ""]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert out.with_suffix(".md").is_file()
    assert report["n"] == 3
    methods = [r["method"] for r in report["same10_comparison"]]
    assert methods == ["human_48h_relabel", "python_rule (tomato_v1)"]
    human = report["same10_comparison"][0]
    assert human["mean_leaf_dice"] == 1.0
    assert report["items"][0]["lesion_dice"] == 1.0
    assert report["items"][2]["lesion_dice"] < 1.0

    # Re-running against its own output must match exactly.
    first = tmp_path / "first.json"
    first.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
    assert irc.main([*base, "--reference", str(first)]) == 0

    # A tampered reference is reported with exit code 1.
    tampered = json.loads(first.read_text(encoding="utf-8"))
    tampered["same10_comparison"][1]["mean_lesion_dice"] = -1.0
    first.write_text(json.dumps(tampered), encoding="utf-8")
    assert irc.main([*base, "--reference", str(first)]) == 1


def test_main_refuses_changed_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work, pairs = _make_work(tmp_path)
    mask = work / "phase1" / "gimp_labeling" / "04_ds17_relabel_10_48h" / "masks" / "02_Leaf.png"
    Image.fromarray(_label(5)).save(mask)
    code = irc.main(
        ["--work", str(work), "--pairs-csv", str(pairs), "--skip-unet", "--reference", ""]
    )
    assert code == 2
    assert "sha256 mismatch" in capsys.readouterr().err


def test_main_refuses_wrong_model(tmp_path: Path) -> None:
    work, pairs = _make_work(tmp_path)
    model = work / "phase4" / "m.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"not a model")
    models = tmp_path / "models.csv"
    models.write_text(
        "method,model_relpath,sha256\nunet_x,phase4/m.onnx," + "0" * 64 + "\n", encoding="utf-8"
    )
    code = irc.main(
        ["--work", str(work), "--pairs-csv", str(pairs), "--models-csv", str(models),
         "--reference", "", "--out-json", str(tmp_path / "r.json")]
    )
    assert code == 2


# ---------------------------------------------------------------------------
# Moved A1-A3 scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "x/phase1/gimp_labeling/03_ds17_val_20/images/a.JPG",
        "x/phase1/gimp_labeling/04_ds17_relabel_10_48h/masks/a.png",
        "x/LeafTrace_sealed/a.png",
        "x\\test_manifest_pending_seal.csv",
    ],
)
def test_exp_guards_refuse_val_relabel_and_sealed(path: str) -> None:
    with pytest.raises(PermissionError):
        exp_a1_a2.check_input_path(path)
    with pytest.raises(PermissionError):
        exp_a3.safe(Path(path))


def test_exp_guards_allow_train_inputs(tmp_path: Path) -> None:
    ok = tmp_path / "phase1" / "gimp_labeling" / "02_ds16_train_20" / "images" / "a.JPG"
    exp_a1_a2.check_input_path(ok)
    assert exp_a3.safe(ok) == ok


def test_exp_paths_follow_work_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    monkeypatch.setenv("LEAFTRACE_WORK", str(tmp_path / "w"))
    monkeypatch.setenv("LEAFTRACE_DATA", str(tmp_path / "d"))
    try:
        a12 = importlib.reload(exp_a1_a2)
        a3 = importlib.reload(exp_a3)
        assert a12.WORK_DIR == tmp_path / "w" / "phase4" / "exp_a1_a3"
        assert a12.ONNX_PATH == tmp_path / "w" / "phase4" / "kaggle_out" / "phase4" / "leaftrace_unet.onnx"
        assert a12.PV_COLOR_DIR == tmp_path / "d" / "raw" / "ds01_plantvillage" / "color"
        assert a3.OUT_DIR == tmp_path / "w" / "phase4" / "exp_a1_a3"
        assert a3.DS16_DIR == tmp_path / "w" / "phase1" / "gimp_labeling" / "02_ds16_train_20"
    finally:
        monkeypatch.undo()
        importlib.reload(exp_a1_a2)
        importlib.reload(exp_a3)


def test_exp_helpers_still_behave() -> None:
    hist = [
        {"epoch": float(e), "val_lesion_dice": 0.5 + 0.01 * e, "val_loss": 1.0, "train_loss": 1.0}
        for e in range(28, 36)
    ]
    summary = exp_a1_a2.history_summary(hist)
    assert summary["best_epoch"] == 35 and summary["last_epoch"] == 35
    assert summary["plateau_epochs_ge_30"] == 6
    assert exp_a1_a2.rank_auc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
    assert exp_a1_a2.t_label(0.1) == "0.10" and exp_a1_a2.t_label("argmax") == "argmax"
    leaf = np.ones((10, 10), bool)
    les = np.zeros((10, 10), bool)
    les[:5] = True
    assert exp_a3.ratio(leaf, les) == 50.0


def test_evidence_originals_kept_with_checksums() -> None:
    folder = EVIDENCE / "phase4" / "2026-12-04_exp_a1_a3"
    sums = {}
    for line in (folder / "SHA256SUMS_evidence.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name.lstrip("*")] = digest
    for name in ("run_a1_a2.py", "run_a3.py"):
        # The sums were taken on Windows, so accept either line ending.
        lf = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        assert sums[name] in {hashlib.sha256(lf).hexdigest(), hashlib.sha256(crlf).hexdigest()}

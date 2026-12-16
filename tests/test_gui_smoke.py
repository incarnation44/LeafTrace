"""Offscreen PySide6 smoke tests and pure overlay rendering tests for LeafTrace GUI."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QItemSelectionModel, QThread
from PySide6.QtWidgets import QApplication

from leaftrace.constants import COLS, DISCLAIMER_CODE
from leaftrace.core.pipeline import analyze_rgb_array, load_profile
from leaftrace.gui.app import LeafTraceMainWindow
from leaftrace.gui.overlays import (
    LIGHTING_MODES,
    analyze_with_masks,
    apply_lighting_mode,
    build_engine_runner,
    render_accessible_overlay,
    render_confidence_map,
    render_diff_map,
)
from leaftrace.record.csv_io import read_csv
from leaftrace.record.sqlite_io import fetch_results, insert_results
from leaftrace.unet.ort_runner import UnetOnnxRunner


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest-gui"])
    assert isinstance(app, QApplication)
    return app


def _make_synthetic_leaf_rgb(
    width: int = 256,
    height: int = 256,
    lesion_radius: float = 24.0,
) -> np.ndarray:
    """Create a synthetic green leaf on uniform background with an optional brown lesion."""
    rgb = np.full((height, width, 3), (205, 205, 200), dtype=np.uint8)
    yy, xx = np.ogrid[:height, :width]
    leaf = ((xx - width / 2.0) ** 2) / ((width * 0.28) ** 2) + (
        (yy - height / 2.0) ** 2
    ) / ((height * 0.34) ** 2) <= 1.0
    rgb[leaf] = (90, 125, 65)
    if lesion_radius > 0.0:
        lesion = leaf & (((xx - width / 2.0) ** 2 + (yy - height / 2.0) ** 2) <= lesion_radius**2)
        rgb[lesion] = (145, 88, 42)
    return np.ascontiguousarray(rgb)


def test_apply_lighting_mode_all_four_modes() -> None:
    src = _make_synthetic_leaf_rgb()
    for mode in LIGHTING_MODES:
        out = apply_lighting_mode(src, mode)
        assert out.shape == src.shape
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]

    orig = apply_lighting_mode(src, "original")
    assert np.array_equal(orig, src)

    low = apply_lighting_mode(src, "low_light")
    assert float(low.mean()) < float(src.mean()) * 0.75

    purple = apply_lighting_mode(src, "purple_led")
    assert float(purple[..., 2].mean()) > float(purple[..., 1].mean())

    gray = apply_lighting_mode(src, "grayscale")
    assert np.array_equal(gray[..., 0], gray[..., 1])
    assert np.array_equal(gray[..., 1], gray[..., 2])

    with pytest.raises(ValueError, match="Unknown lighting mode"):
        apply_lighting_mode(src, "invalid_mode")


def test_render_accessible_overlay_and_diff_map() -> None:
    src = _make_synthetic_leaf_rgb()
    h, w = src.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    leaf_mask = ((xx - 128.0) ** 2) / (72.0**2) + ((yy - 128.0) ** 2) / (86.0**2) <= 1.0
    lesion_a = leaf_mask & (((xx - 120.0) ** 2 + (yy - 128.0) ** 2) <= 22.0**2)
    lesion_b = leaf_mask & (((xx - 138.0) ** 2 + (yy - 128.0) ** 2) <= 22.0**2)

    overlay = render_accessible_overlay(src, leaf_mask, lesion_a, opacity=0.45)
    assert overlay.shape == src.shape
    assert overlay.dtype == np.uint8
    assert overlay.flags["C_CONTIGUOUS"]
    assert not np.array_equal(overlay, src)
    # Verify diagonal hatch introduces distinct bright/dark luminance contrast inside lesion
    lesion_luma = overlay[lesion_a].mean(axis=-1)
    assert float(lesion_luma.max() - lesion_luma.min()) > 80.0

    diff = render_diff_map(src, lesion_a, lesion_b)
    assert diff.shape == src.shape
    assert diff.dtype == np.uint8
    assert diff.flags["C_CONTIGUOUS"]

    agree_px = diff[lesion_a & lesion_b].mean(axis=0)
    a_only_px = diff[lesion_a & (~lesion_b)].mean(axis=0)
    b_only_px = diff[(~lesion_a) & lesion_b].mean(axis=0)
    # Agreement emphasizes green, A-only emphasizes blue, B-only emphasizes orange (red > blue)
    assert agree_px[1] > agree_px[0]
    assert a_only_px[2] > a_only_px[0]
    assert b_only_px[0] > b_only_px[2]


def test_analyze_with_masks_and_engine_seam() -> None:
    profile = load_profile()
    src = _make_synthetic_leaf_rgb(lesion_radius=24.0)

    res_masks, (work_rgb, leaf_mask, lesion_mask) = analyze_with_masks(
        src, profile, file_path="synth_leaf.png", leaf_method="border_mad16"
    )
    res_core = analyze_rgb_array(
        src, profile, file_path="synth_leaf.png", leaf_method="border_mad16"
    )

    assert res_masks.status == "ok"
    assert res_masks.leaf_px == res_core.leaf_px
    assert res_masks.lesion_px == res_core.lesion_px
    assert res_masks.ratio_pct == res_core.ratio_pct
    assert res_masks.grade == res_core.grade
    assert work_rgb.shape == src.shape
    assert leaf_mask.dtype == np.bool_
    assert lesion_mask.dtype == np.bool_
    assert int(np.sum(leaf_mask)) == res_masks.leaf_px
    assert int(np.sum(lesion_mask)) == res_masks.lesion_px

    runner = build_engine_runner("python_rule", profile)
    r2, _ = runner(src, file_path="synth_leaf.png")
    assert r2.ratio_pct == res_masks.ratio_pct

    with pytest.raises(FileNotFoundError, match="Phase 4"):
        build_engine_runner("python_unet", profile, model_path="nonexistent_model_for_test.onnx")

    conf = np.linspace(0.2, 0.99, src.shape[0] * src.shape[1], dtype=np.float32).reshape(
        src.shape[:2]
    )
    conf_rgb = render_confidence_map(src, conf, opacity=0.6)
    assert conf_rgb.shape == src.shape
    assert conf_rgb.dtype == np.uint8
    assert conf_rgb.flags["C_CONTIGUOUS"]
    assert not np.array_equal(conf_rgb, src)


def test_main_window_4_tabs_end_to_end(qapp: QApplication, tmp_path: Path) -> None:
    db_path = tmp_path / "gui_smoke.sqlite"
    img_ok_1 = tmp_path / "leaf_g2.png"
    img_ok_2 = tmp_path / "leaf_g4.png"
    img_corrupt = tmp_path / "corrupt.png"

    Image.fromarray(_make_synthetic_leaf_rgb(lesion_radius=22.0)).save(img_ok_1)
    Image.fromarray(_make_synthetic_leaf_rgb(lesion_radius=48.0)).save(img_ok_2)
    img_corrupt.write_bytes(b"not-a-valid-png-payload")

    win = LeafTraceMainWindow(db_path=db_path)
    try:
        # 1. Verify persistent non-diagnostic banner and 4 tabs
        assert DISCLAIMER_CODE in win.disclaimer_banner.text_label.text()
        assert win.tabs.count() == 4
        tab_titles = [win.tabs.tabText(i) for i in range(4)]
        assert "입력" in tab_titles[0]
        assert "분석" in tab_titles[1]
        assert "이력" in tab_titles[2]
        assert "환경" in tab_titles[3]

        # 2. Tab 1: valid single-image analysis + corrupt image error handling
        res_ok1 = win.input_tab.analyze_single_file(img_ok_1, save_to_db=True)
        assert res_ok1.status == "ok"
        assert res_ok1.ratio_pct is not None and res_ok1.ratio_pct > 0.0
        assert win.analysis_tab.current_result is not None
        assert win.analysis_tab.current_result.leaf_px == res_ok1.leaf_px

        res_bad = win.input_tab.analyze_single_file(img_corrupt, save_to_db=True)
        assert res_bad.status == "error"
        assert res_bad.error_code == "ERR_DECODE_FAILED"
        assert "ERR_DECODE_FAILED" in win.input_tab.guidance_label.text()

        # Analyze second valid image so History has >= 2 ok rows for comparison
        res_ok2 = win.input_tab.analyze_single_file(img_ok_2, save_to_db=True)
        assert res_ok2.status == "ok"
        assert (res_ok2.ratio_pct or 0.0) > (res_ok1.ratio_pct or 0.0)

        # 3. Tab 2: lighting switch delta calculation + Phase 4 U-Net placeholder
        win.analysis_tab.set_lighting_mode("original")
        assert win.analysis_tab.delta_pp == 0.0

        win.analysis_tab.set_lighting_mode("grayscale")
        assert win.analysis_tab.current_result is not None
        assert "LOW_CHROMA" in win.analysis_tab.current_result.qc_flags
        assert win.analysis_tab.delta_pp is not None
        assert "%p" in win.analysis_tab.lbl_delta.text()

        win.analysis_tab.set_lighting_mode("purple_led")
        assert win.analysis_tab.delta_pp is not None

        win.analysis_tab.set_engine("python_unet")
        assert "Phase 4" in win.analysis_tab.notice_label.text()
        win.analysis_tab.set_engine("python_rule")

        # 4. Tab 3: SQLite history load, filtering, 2-row comparison, CSV + SQLite export
        win.history_tab.reload()
        assert win.history_tab.table.columnCount() == len(COLS)
        assert len(win.history_tab.filtered_rows) == 3

        # Filter to status == ok (should yield 2 rows)
        win.history_tab.status_filter.setCurrentText("ok")
        assert len(win.history_tab.filtered_rows) == 2

        # Select both rows in the table and trigger 2-row side-by-side comparison
        sel_model = win.history_tab.table.selectionModel()
        assert sel_model is not None
        sel_model.clearSelection()
        sel_model.select(
            win.history_tab.table.model().index(0, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        sel_model.select(
            win.history_tab.table.model().index(1, 0),
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        diff = win.history_tab.compare_selected_rows()
        assert diff is not None
        assert diff["ratio_diff_pp"] is not None
        assert diff["ratio_diff_pp"] != 0.0
        assert "비교 완료" in win.history_tab.comparison_panel.summary_label.text()

        # Insert a formula-prefixed sample_id row to verify spreadsheet_safe=True CSV export
        formula_rec = res_ok1.to_record_dict()
        formula_rec["result_id"] = "formula_test_0001"
        formula_rec["sample_id"] = "=SUM(A1:A2)"
        insert_results(db_path, [formula_rec])
        win.history_tab.reload()

        csv_out = tmp_path / "export_safe.csv"
        exported_n = win.history_tab.export_filtered_csv(csv_out, spreadsheet_safe=True)
        assert exported_n == len(win.history_tab.filtered_rows)
        raw_csv_text = csv_out.read_text(encoding="utf-8")
        assert "'=SUM(A1:A2)" in raw_csv_text
        parsed = read_csv(csv_out)
        assert len(parsed) == exported_n

        sqlite_copy = tmp_path / "export_copy.sqlite"
        copied_n = win.history_tab.export_filtered_sqlite(sqlite_copy)
        assert copied_n == exported_n
        assert len(fetch_results(sqlite_copy)) == copied_n

        # 5. Tab 4: Environment metadata & DS-11 55-case self-check
        assert win.environment_tab.lbl_profile_ver.text() == win.profile.version
        assert win.environment_tab.lbl_params_hash.text() == win.profile.params_hash
        assert win.environment_tab.lbl_engine.text() == "python_rule"
        assert str(db_path) in win.environment_tab.lbl_db_path.text()
        assert DISCLAIMER_CODE in win.environment_tab.disclaimer_text.toPlainText()

        summary = win.environment_tab.run_self_check()
        assert summary.total == 55
        assert summary.passed == 55
        assert summary.failed == 0
        assert "PASS: 55 / 55" in win.environment_tab.ds11_status_label.text()

        qapp.processEvents()
    finally:
        win.close()
        qapp.processEvents()


def test_batch_qthread_worker_persists_records(qapp: QApplication, tmp_path: Path) -> None:
    db_path = tmp_path / "batch_smoke.sqlite"
    img_a = tmp_path / "batch_a.png"
    img_b = tmp_path / "batch_bad.png"
    Image.fromarray(_make_synthetic_leaf_rgb(lesion_radius=18.0)).save(img_a)
    img_b.write_bytes(b"corrupt-bytes")

    win = LeafTraceMainWindow(db_path=db_path)
    try:
        added = win.input_tab.add_files([img_a, img_b])
        assert added == 2
        assert win.input_tab.start_batch() is True

        # Wait for the worker thread to finish while pumping Qt events
        for _ in range(200):
            qapp.processEvents()
            if win.input_tab.btn_batch_run.isEnabled():
                break
            time.sleep(0.02)

        assert win.input_tab.btn_batch_run.isEnabled()
        assert win.input_tab.progress_bar.value() == 2
        rows = fetch_results(db_path)
        assert len(rows) == 2
        statuses = {str(r["status"]) for r in rows}
        assert statuses == {"ok", "error"}
    finally:
        win.close()
        qapp.processEvents()

    # close() must join the QThread and release the worker on the GUI thread, even when
    # the thread is still inside its finish routine (Qt6 isRunning() is already False there).
    assert win.input_tab._worker_thread is None
    assert win.input_tab._worker is None


def test_batch_qthread_immediate_restart_and_cancel_cleanup(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Restarting right on completion must join/release the finishing QThread without leaking."""
    db_path = tmp_path / "batch_restart.sqlite"
    img_a = tmp_path / "leaf.png"
    Image.fromarray(_make_synthetic_leaf_rgb(lesion_radius=18.0)).save(img_a)

    win = LeafTraceMainWindow(db_path=db_path)
    try:
        assert win.input_tab.add_files([img_a]) == 1

        # Trigger immediate restart right after btn_batch_run re-enables (before
        # _on_thread_cleaned runs, when Qt6 isRunning() may already be False).
        for _ in range(5):
            assert win.input_tab.start_batch() is True
            for _ in range(200):
                qapp.processEvents()
                if win.input_tab.btn_batch_run.isEnabled():
                    break
                time.sleep(0.01)
            assert win.input_tab.btn_batch_run.isEnabled()

        # Drain deferred deleteLater() events for previous QThreads and verify no leak.
        for _ in range(200):
            qapp.processEvents()
            if win.input_tab._worker_thread is None:
                break
            time.sleep(0.01)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert len(win.input_tab.findChildren(QThread)) == 0
        assert len(fetch_results(db_path)) == 5

        # Immediate stop_worker() mid-flight must cleanly join, release, and re-enable controls.
        assert win.input_tab.start_batch() is True
        win.input_tab.stop_worker()
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert win.input_tab._worker_thread is None
        assert win.input_tab._worker is None
        assert len(win.input_tab.findChildren(QThread)) == 0
        assert win.input_tab.btn_batch_run.isEnabled()
        assert not win.input_tab.btn_cancel.isEnabled()
    finally:
        win.close()
        qapp.processEvents()


class _FakeOrtSession:
    """Deterministic fake ORT session producing a leaf + central lesion logits tensor."""

    def get_inputs(self) -> list[object]:
        return [type("IO", (), {"name": "input"})()]

    def get_outputs(self) -> list[object]:
        return [type("IO", (), {"name": "logits"})()]

    def run(self, _outputs: list[str], _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        logits = np.full((1, 3, 256, 256), -4.0, dtype=np.float32)
        logits[0, 0, :, :] = 4.0
        yy, xx = np.ogrid[:256, :256]
        leaf = ((xx - 128.0) ** 2) / (72.0**2) + ((yy - 128.0) ** 2) / (86.0**2) <= 1.0
        lesion = leaf & (((xx - 124.0) ** 2 + (yy - 128.0) ** 2) <= 28.0**2)
        logits[0, 0, leaf] = -4.0
        logits[0, 1, leaf] = 4.0
        logits[0, 1, lesion] = -3.0
        logits[0, 2, lesion] = 5.0
        return [logits]


def test_gui_unet_engine_compare_both_and_confidence_map(
    qapp: QApplication, tmp_path: Path
) -> None:
    db_path = tmp_path / "gui_unet.sqlite"
    fake_sha = "a1b2c3d4" * 8
    profile = load_profile()
    fake_runner = UnetOnnxRunner(
        tmp_path / "leaftrace_unet.onnx",
        profile,
        session=_FakeOrtSession(),
        model_sha=fake_sha,
    )

    win = LeafTraceMainWindow(db_path=db_path, profile=profile)
    try:
        src = _make_synthetic_leaf_rgb(lesion_radius=20.0)
        win.analysis_tab.load_image_rgb(src, file_path="demo_leaf.png")
        win.analysis_tab.set_unet_runner(fake_runner)

        assert fake_sha[:16] in win.environment_tab.lbl_model_sha.text()

        # Pure U-Net mode + confidence map toggle
        win.analysis_tab.set_engine("python_unet")
        assert win.analysis_tab.current_result is not None
        assert win.analysis_tab.current_result.engine == "python_unet"
        assert win.analysis_tab.current_result.model_sha == fake_sha
        assert win.analysis_tab.current_confidence is not None
        win.analysis_tab.set_right_view("confidence")
        assert "확신도" in win.analysis_tab.canvas_diff.title_label.text()

        # Side-by-side Rule vs U-Net comparison mode + lighting switch + dual DB persist
        win.analysis_tab.set_engine("compare_both")
        win.analysis_tab.set_right_view("diff")
        assert win.analysis_tab.current_result is not None
        assert win.analysis_tab.current_result.engine == "python_rule"
        assert win.analysis_tab.compare_result is not None
        assert win.analysis_tab.compare_result.engine == "python_unet"
        assert "U-Net − 규칙" in win.analysis_tab.lbl_delta.text()
        assert "규칙 vs U-Net" in win.analysis_tab.canvas_diff.title_label.text()

        win.analysis_tab.set_lighting_mode("purple_led")
        assert win.analysis_tab.compare_result is not None
        assert win.analysis_tab.compare_result.condition == "purple_led"

        assert win.analysis_tab.save_current_result() is True
        saved_rows = fetch_results(db_path)
        assert {str(r["engine"]) for r in saved_rows} == {"python_rule", "python_unet"}

        qapp.processEvents()
    finally:
        win.close()
        qapp.processEvents()


def test_gui_refuses_sealed_paths(qapp: QApplication, tmp_path: Path) -> None:
    """GUI file add, folder add, preview, and single analysis all refuse sealed paths."""
    db_path = tmp_path / "gui_guard.sqlite"
    fake_path = tmp_path / ("Leaf" + "Trace_sealed") / "leaf.png"
    win = LeafTraceMainWindow(db_path=db_path)
    try:
        with pytest.raises(PermissionError):
            win.input_tab.add_files([fake_path])
        with pytest.raises(PermissionError):
            win.input_tab.add_folder(fake_path.parent)
        assert win.input_tab.preview_file(fake_path) is False
        with pytest.raises(PermissionError):
            win.input_tab.analyze_single_file(fake_path)
        qapp.processEvents()
    finally:
        win.close()
        qapp.processEvents()


def test_gui_unet_single_inference_and_stale_engine_guard(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Each engine switch runs U-Net at most once, and missing-model state blocks mislabeling/save."""
    db_path = tmp_path / "gui_unet_count.sqlite"
    fake_sha = "b2c3d4e5" * 8
    profile = load_profile()

    class _CountingSession(_FakeOrtSession):
        def __init__(self) -> None:
            self.calls = 0

        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls += 1
            return super().run(outputs, feeds)

    sess = _CountingSession()
    fake_runner = UnetOnnxRunner(
        tmp_path / "leaftrace_unet.onnx",
        profile,
        session=sess,
        model_sha=fake_sha,
    )

    win = LeafTraceMainWindow(db_path=db_path, profile=profile)
    try:
        src = _make_synthetic_leaf_rgb(lesion_radius=20.0)
        win.analysis_tab.load_image_rgb(src, file_path="count_leaf.png")
        win.analysis_tab.set_unet_runner(fake_runner)
        assert sess.calls == 0

        # Switching to python_unet on original lighting runs U-Net ONCE (not twice).
        win.analysis_tab.set_engine("python_unet")
        assert sess.calls == 1

        # Switching to compare_both runs U-Net ONCE (not twice).
        win.analysis_tab.set_engine("compare_both")
        assert sess.calls == 2

        # Clearing runner & switching to python_unet without a model must not mislabel or save stale rule.
        win.analysis_tab.set_engine("python_rule")
        win.analysis_tab.set_unet_runner(None)
        win.analysis_tab.set_engine("python_unet")
        win.analysis_tab.opacity_slider.setValue(60)
        assert "엔진: python_rule" in win.analysis_tab.canvas_original.subtitle_label.text()
        assert win.analysis_tab.save_current_result() is False
        assert fetch_results(db_path) == []
    finally:
        win.close()
        qapp.processEvents()


def test_gui_batch_locks_controls_and_sqlite_export_safety(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Batch run disables queue/DB mutation controls; SQLite export/reload handles edge cases."""
    db_path = tmp_path / "gui_safety.sqlite"
    empty_db = tmp_path / "empty_zero_bytes.sqlite"
    empty_db.write_bytes(b"")
    img_a = tmp_path / "leaf_safe.png"
    Image.fromarray(_make_synthetic_leaf_rgb(lesion_radius=20.0)).save(img_a)

    win = LeafTraceMainWindow(db_path=db_path)
    try:
        # Reloading an existing 0-byte SQLite file initializes schema cleanly without crashing.
        win.history_tab.set_db_path(empty_db)
        assert win.history_tab.reload() == 0
        win.history_tab.set_db_path(db_path)

        win.input_tab.analyze_single_file(img_a, save_to_db=True)
        win.history_tab.reload()
        assert len(win.history_tab.filtered_rows) == 1

        # Exporting onto the active DB path is rejected.
        with pytest.raises(ValueError, match="활성 DB"):
            win.history_tab.export_filtered_sqlite(db_path)

        # Exporting over an existing path with stale -wal/-shm sidecars cleans them cleanly.
        copy_db = tmp_path / "copy_out.sqlite"
        copy_db.write_bytes(b"stale-db")
        wal = Path(f"{copy_db}-wal")
        shm = Path(f"{copy_db}-shm")
        wal.write_bytes(b"stale-wal")
        shm.write_bytes(b"stale-shm")
        assert win.history_tab.export_filtered_sqlite(copy_db) == 1
        assert not wal.exists()
        assert not shm.exists()
        assert len(fetch_results(copy_db)) == 1

        # Starting batch disables queue/DB buttons; stopping re-enables them.
        assert win.input_tab.start_batch() is True
        assert not win.input_tab.btn_clear.isEnabled()
        assert not win.input_tab.btn_add_file.isEnabled()
        assert not win.input_tab.btn_add_folder.isEnabled()
        assert not win.input_tab.btn_db_browse.isEnabled()
        assert win.input_tab.stop_worker(timeout_ms=None) is True
        assert win.input_tab.btn_clear.isEnabled()
        assert win.input_tab.btn_add_file.isEnabled()
        assert win.input_tab.btn_add_folder.isEnabled()
        assert win.input_tab.btn_db_browse.isEnabled()
    finally:
        win.close()
        qapp.processEvents()

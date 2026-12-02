"""Reusable PySide6 Qt6 widgets, workers, and 4-screen tab panels for LeafTrace."""
from __future__ import annotations

import platform
import sqlite3
import threading
from pathlib import Path

import cv2
import numpy as np
import PIL
import PySide6
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from leaftrace.constants import COLS, DISCLAIMER_CODE, ENGINES, GRADE_LABELS, QC_FLAGS
from leaftrace.core.io import load_image_srgb
from leaftrace.core.leaf_seg import LEAF_METHODS
from leaftrace.core.pipeline import analyze_image
from leaftrace.core.types import AnalysisResult, RuleProfile
from leaftrace.gui.overlays import (
    DISCLAIMER_FULL,
    DISCLAIMER_SHORT,
    ENGINE_LABELS,
    LIGHTING_LABELS,
    LIGHTING_MODES,
    QC_FLAG_DESCRIPTIONS,
    DS11CheckSummary,
    MaskTriplet,
    apply_lighting_mode,
    build_engine_runner,
    format_error_guidance,
    render_accessible_overlay,
    render_diff_map,
    run_ds11_self_check,
)
from leaftrace.record.csv_io import write_csv
from leaftrace.record.sqlite_io import fetch_results, init_db, insert_results

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)


def rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    """Convert a contiguous uint8 (H, W, 3) RGB NumPy array into a memory-safe QPixmap."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    bytes_per_line = 3 * w
    # Deep copy so QImage owns its buffer independently of NumPy GC lifetime.
    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class DisclaimerBanner(QFrame):
    """Persistent top non-diagnostic notice banner (NON_DIAGNOSTIC_V1)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("disclaimerBanner")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)

        badge = QLabel(DISCLAIMER_CODE, self)
        badge.setObjectName("disclaimerBadge")
        layout.addWidget(badge)

        self.text_label = QLabel(DISCLAIMER_SHORT, self)
        self.text_label.setObjectName("disclaimerText")
        self.text_label.setWordWrap(True)
        layout.addWidget(self.text_label, stretch=1)


class ImageCanvas(QFrame):
    """Aspect-ratio-preserving image preview pane with title and legend subtitle."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        placeholder: str = "이미지가 없습니다.",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("imageCanvas")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        self.title_label = QLabel(title, self)
        self.title_label.setObjectName("canvasTitle")
        layout.addWidget(self.title_label)

        self.subtitle_label = QLabel(subtitle, self)
        self.subtitle_label.setObjectName("canvasSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        layout.addWidget(self.subtitle_label)

        self.image_label = QLabel(placeholder, self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(180, 150)
        self.image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.image_label.setObjectName("canvasImage")
        layout.addWidget(self.image_label, stretch=1)

    def set_rgb(self, rgb: np.ndarray | None, subtitle: str | None = None) -> None:
        """Render an RGB uint8 NumPy array or reset to placeholder."""
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
            self.subtitle_label.setVisible(bool(subtitle))
        if rgb is None:
            self._pixmap = None
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(self._placeholder)
            return
        self._pixmap = rgb_to_qpixmap(rgb)
        self.image_label.setText("")
        self._refresh_scaled_pixmap()

    def clear(self, message: str | None = None) -> None:
        """Clear displayed image and optionally show a custom placeholder message."""
        if message is not None:
            self._placeholder = message
        self.set_rgb(None)

    def _refresh_scaled_pixmap(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        target = self.image_label.size()
        if target.width() <= 4 or target.height() <= 4:
            self.image_label.setPixmap(self._pixmap)
            return
        scaled = self._pixmap.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()


class QcBadgeStrip(QWidget):
    """Display all 9 canonical QC flags with active/inactive visual state."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._badges: dict[str, QLabel] = {}
        self._active: tuple[str, ...] = ()

        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)

        for idx, flag in enumerate(QC_FLAGS):
            lbl = QLabel(flag, self)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setToolTip(QC_FLAG_DESCRIPTIONS.get(flag, flag))
            lbl.setProperty("qcActive", "false")
            lbl.setObjectName("qcBadge")
            row, col = divmod(idx, 3)
            grid.addWidget(lbl, row, col)
            self._badges[flag] = lbl

        self.set_active_flags(())

    @property
    def active_flags(self) -> tuple[str, ...]:
        return self._active

    def set_active_flags(self, flags: tuple[str, ...] | list[str]) -> None:
        """Highlight triggered QC flags and dim inactive ones."""
        active_set = set(flags)
        self._active = tuple(f for f in QC_FLAGS if f in active_set)
        for flag, lbl in self._badges.items():
            is_on = flag in active_set
            lbl.setProperty("qcActive", "true" if is_on else "false")
            lbl.setStyleSheet(
                "QLabel { background-color: #b45309; color: #ffffff; "
                "border: 1px solid #92400e; border-radius: 4px; "
                "padding: 3px 6px; font-weight: 600; font-size: 11px; }"
                if is_on
                else "QLabel { background-color: #e5e7eb; color: #6b7280; "
                "border: 1px solid #d1d5db; border-radius: 4px; "
                "padding: 3px 6px; font-weight: 400; font-size: 11px; }"
            )


class BatchAnalysisWorker(QObject):
    """Cancellable QObject worker moved to a QThread for batch image analysis."""

    progress = Signal(int, int, str)
    item_finished = Signal(object, str)
    batch_finished = Signal(int, int, bool)
    error_occurred = Signal(str)

    def __init__(
        self,
        file_paths: list[Path],
        profile: RuleProfile,
        db_path: Path,
        leaf_method: str = "border_mad16",
    ) -> None:
        super().__init__()
        self._file_paths = list(file_paths)
        self._profile = profile
        self._db_path = Path(db_path)
        self._leaf_method = leaf_method
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        """Signal the worker loop to stop before the next file."""
        self._cancel_event.set()

    @Slot()
    def run(self) -> None:
        """Analyze each queued file, persist to SQLite, and emit progress signals."""
        total = len(self._file_paths)
        ok_count = 0
        err_count = 0
        cancelled = False
        try:
            init_db(self._db_path)
            for idx, path in enumerate(self._file_paths, start=1):
                if self._cancel_event.is_set():
                    cancelled = True
                    break
                res = analyze_image(
                    path,
                    self._profile,
                    display_path=path.name,
                    leaf_method=self._leaf_method,
                )
                insert_results(self._db_path, [res.to_record_dict()])
                if res.status == "error":
                    err_count += 1
                else:
                    ok_count += 1
                self.item_finished.emit(res, str(path))
                self.progress.emit(idx, total, path.name)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.batch_finished.emit(ok_count, err_count, cancelled)


class InputTab(QWidget):
    """Tab 1 (입력): single/folder selection, preview, error guidance, and batch runner."""

    single_analysis_ready = Signal(object, object, str)
    db_updated = Signal()
    db_path_changed = Signal(str)

    def __init__(
        self,
        profile: RuleProfile,
        db_path: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._profile = profile
        self._db_path = Path(db_path)
        self._files: list[Path] = []
        self._file_rows: dict[str, int] = {}
        self._leaf_method = "border_mad16"

        self._worker_thread: QThread | None = None
        self._worker: BatchAnalysisWorker | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Top toolbar: file/folder selection and DB path
        top_bar = QHBoxLayout()
        self.btn_add_file = QPushButton("단일 이미지 선택", self)
        self.btn_add_file.clicked.connect(self._on_browse_files)
        top_bar.addWidget(self.btn_add_file)

        self.btn_add_folder = QPushButton("폴더 선택", self)
        self.btn_add_folder.clicked.connect(self._on_browse_folder)
        top_bar.addWidget(self.btn_add_folder)

        self.btn_clear = QPushButton("목록 초기화", self)
        self.btn_clear.clicked.connect(self.clear_files)
        top_bar.addWidget(self.btn_clear)

        top_bar.addSpacing(12)
        top_bar.addWidget(QLabel("SQLite DB:", self))
        self.db_path_edit = QLineEdit(str(self._db_path), self)
        self.db_path_edit.setReadOnly(True)
        top_bar.addWidget(self.db_path_edit, stretch=1)

        self.btn_db_browse = QPushButton("DB 변경", self)
        self.btn_db_browse.clicked.connect(self._on_browse_db)
        top_bar.addWidget(self.btn_db_browse)
        root.addLayout(top_bar)

        # Guidance / error status banner
        self.guidance_label = QLabel(
            "이미지 파일 또는 폴더를 선택해 미리보기 및 정량 분석을 시작하세요.", self
        )
        self.guidance_label.setObjectName("guidanceBanner")
        self.guidance_label.setWordWrap(True)
        root.addWidget(self.guidance_label)

        # Middle split: file list table + preview pane
        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        self.file_table = QTableWidget(0, 6, self)
        self.file_table.setHorizontalHeaderLabels(
            ["파일명", "경로", "상태", "등급", "병반비율(%)", "안내 / 오류"]
        )
        self.file_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.file_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.file_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.file_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.file_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.file_table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeMode.Stretch
        )
        self.file_table.itemSelectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self.file_table)

        self.preview_canvas = ImageCanvas(
            "선택 이미지 미리보기",
            subtitle="목록에서 항목을 선택하면 sRGB 정규화 미리보기가 표시됩니다.",
            placeholder="선택된 이미지가 없습니다.",
            parent=self,
        )
        splitter.addWidget(self.preview_canvas)
        splitter.setSizes([580, 360])
        root.addWidget(splitter, stretch=1)

        # Bottom execution controls
        ctrl_bar = QHBoxLayout()
        self.btn_analyze_one = QPushButton("선택 이미지 분석", self)
        self.btn_analyze_one.clicked.connect(self._on_analyze_selected)
        ctrl_bar.addWidget(self.btn_analyze_one)

        self.btn_batch_run = QPushButton("일괄 분석 시작", self)
        self.btn_batch_run.clicked.connect(self.start_batch)
        ctrl_bar.addWidget(self.btn_batch_run)

        self.btn_cancel = QPushButton("취소", self)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_batch)
        ctrl_bar.addWidget(self.btn_cancel)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        ctrl_bar.addWidget(self.progress_bar, stretch=1)

        self.batch_status_label = QLabel("대기 중", self)
        ctrl_bar.addWidget(self.batch_status_label)
        root.addLayout(ctrl_bar)

    def set_db_path(self, db_path: str | Path) -> None:
        """Update target SQLite DB path."""
        self._db_path = Path(db_path)
        self.db_path_edit.setText(str(self._db_path))
        self.db_path_changed.emit(str(self._db_path))

    def set_leaf_method(self, leaf_method: str) -> None:
        """Keep batch leaf segmentation method aligned with Analysis tab."""
        if leaf_method in LEAF_METHODS:
            self._leaf_method = leaf_method

    def add_files(self, paths: list[str | Path]) -> int:
        """Append unique file paths to the input queue and return count added."""
        added = 0
        for raw in paths:
            p = Path(raw)
            key = str(p)
            if key in self._file_rows:
                continue
            row = self.file_table.rowCount()
            self.file_table.insertRow(row)
            self._files.append(p)
            self._file_rows[key] = row

            self.file_table.setItem(row, 0, QTableWidgetItem(p.name))
            self.file_table.setItem(row, 1, QTableWidgetItem(key))
            self.file_table.setItem(row, 2, QTableWidgetItem("대기"))
            self.file_table.setItem(row, 3, QTableWidgetItem("-"))
            self.file_table.setItem(row, 4, QTableWidgetItem("-"))
            self.file_table.setItem(row, 5, QTableWidgetItem(""))
            added += 1

        if added > 0 and self.file_table.currentRow() < 0:
            self.file_table.selectRow(0)
        self._set_guidance(f"총 {len(self._files)}개 파일이 목록에 등록되어 있습니다.", is_error=False)
        return added

    def add_folder(self, folder: str | Path) -> int:
        """Recursively collect supported image files inside a folder."""
        root = Path(folder)
        if not root.is_dir():
            self._set_guidance("선택한 폴더가 존재하지 않습니다.", is_error=True)
            return 0
        found = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not found:
            self._set_guidance("폴더에서 지원되는 이미지 파일을 찾지 못했습니다.", is_error=True)
            return 0
        return self.add_files(found)

    def clear_files(self) -> None:
        """Clear queued files and reset preview."""
        self._files.clear()
        self._file_rows.clear()
        self.file_table.setRowCount(0)
        self.preview_canvas.clear("선택된 이미지가 없습니다.")
        self.progress_bar.setValue(0)
        self.batch_status_label.setText("대기 중")
        self._set_guidance("목록이 초기화되었습니다.", is_error=False)

    def preview_file(self, path: str | Path) -> bool:
        """Load image safely via load_image_srgb; show Korean guidance on invalid files."""
        p = Path(path)
        try:
            loaded = load_image_srgb(p, rel_display_path=p.name)
        except ValueError as exc:
            code = str(exc).split(":", 1)[0]
            msg = format_error_guidance(code, str(exc))
            self.preview_canvas.clear("미리보기 불가 (오류 파일)")
            self._set_guidance(msg, is_error=True)
            return False

        self.preview_canvas.set_rgb(
            loaded.rgb,
            subtitle=(
                f"{loaded.file_path} | {loaded.image_w}x{loaded.image_h} "
                f"| 모드 {loaded.src_mode} | EXIF {loaded.exif_orientation}"
            ),
        )
        self._set_guidance(f"정상 이미지 확인: {loaded.file_path}", is_error=False)
        return True

    def analyze_single_file(
        self,
        path: str | Path,
        *,
        save_to_db: bool = True,
    ) -> AnalysisResult:
        """Analyze one file cleanly, record to SQLite, and emit result to Analysis tab."""
        p = Path(path)
        if str(p) not in self._file_rows:
            self.add_files([p])

        res = analyze_image(
            p,
            self._profile,
            display_path=p.name,
            leaf_method=self._leaf_method,
        )
        if save_to_db:
            insert_results(self._db_path, [res.to_record_dict()])

        self._update_table_row(str(p), res)
        if res.status == "error":
            detail = str(res.extra.get("error_detail", ""))
            msg = format_error_guidance(res.error_code, detail)
            self._set_guidance(msg, is_error=True)
            self.preview_canvas.clear("분석 실패 (손상/지원 불가 파일)")
        else:
            loaded = load_image_srgb(p, rel_display_path=p.name)
            self.preview_canvas.set_rgb(
                loaded.rgb,
                subtitle=f"{loaded.file_path} | {loaded.image_w}x{loaded.image_h}",
            )
            ratio_txt = f"{res.ratio_pct:.2f}%" if res.ratio_pct is not None else "N/A"
            self._set_guidance(
                f"분석 완료: {p.name} — 상태 {res.status}, 등급 {res.grade or '-'}, "
                f"병반 비율 {ratio_txt}",
                is_error=False,
            )
            self.single_analysis_ready.emit(loaded.rgb, res, str(p))

        if save_to_db:
            self.db_updated.emit()
        return res

    def start_batch(self) -> bool:
        """Launch background QThread batch analysis over all queued files."""
        if not self._files:
            self._set_guidance("일괄 분석할 파일이 없습니다. 먼저 이미지를 추가하세요.", is_error=True)
            return False
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return False

        self.progress_bar.setRange(0, len(self._files))
        self.progress_bar.setValue(0)
        self.btn_batch_run.setEnabled(False)
        self.btn_analyze_one.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.batch_status_label.setText(f"진행 중 (0/{len(self._files)})")

        thread = QThread(self)
        worker = BatchAnalysisWorker(
            self._files,
            self._profile,
            self._db_path,
            leaf_method=self._leaf_method,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_batch_progress)
        worker.item_finished.connect(self._on_batch_item_finished)
        worker.error_occurred.connect(self._on_batch_error)
        worker.batch_finished.connect(self._on_batch_finished)
        worker.batch_finished.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_thread_cleaned)

        self._worker_thread = thread
        self._worker = worker
        thread.start()
        return True

    def cancel_batch(self) -> None:
        """Request cooperative cancellation of the running batch worker."""
        if self._worker is not None:
            self._worker.request_cancel()
            self.btn_cancel.setEnabled(False)
            self.batch_status_label.setText("취소 요청됨...")

    def stop_worker(self, timeout_ms: int = 5000) -> None:
        """Cancel and join any active batch QThread cleanly before widget destruction."""
        if self._worker is not None:
            self._worker.request_cancel()
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(timeout_ms)

    def _update_table_row(self, path_key: str, res: AnalysisResult) -> None:
        row = self._file_rows.get(path_key)
        if row is None:
            return
        ratio_txt = f"{res.ratio_pct:.2f}" if res.ratio_pct is not None else "-"
        grade_txt = res.grade or "-"
        if res.status == "error":
            note = format_error_guidance(
                res.error_code, str(res.extra.get("error_detail", ""))
            )
        elif res.qc_flags:
            note = f"QC: {', '.join(res.qc_flags)}"
        else:
            note = "정상"

        self.file_table.setItem(row, 2, QTableWidgetItem(res.status))
        self.file_table.setItem(row, 3, QTableWidgetItem(grade_txt))
        self.file_table.setItem(row, 4, QTableWidgetItem(ratio_txt))
        self.file_table.setItem(row, 5, QTableWidgetItem(note))

    def _set_guidance(self, text: str, *, is_error: bool) -> None:
        self.guidance_label.setText(text)
        if is_error:
            self.guidance_label.setStyleSheet(
                "QLabel { background-color: #fef2f2; color: #991b1b; "
                "border: 1px solid #fecaca; border-radius: 4px; padding: 6px 10px; }"
            )
        else:
            self.guidance_label.setStyleSheet(
                "QLabel { background-color: #f0fdf4; color: #166534; "
                "border: 1px solid #bbf7d0; border-radius: 4px; padding: 6px 10px; }"
            )

    @Slot()
    def _on_browse_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "이미지 파일 선택",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All Files (*)",
        )
        if paths:
            self.add_files(paths)

    @Slot()
    def _on_browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "이미지 폴더 선택")
        if folder:
            self.add_folder(folder)

    @Slot()
    def _on_browse_db(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "SQLite DB 파일 선택",
            str(self._db_path),
            "SQLite DB (*.sqlite *.db);;All Files (*)",
        )
        if selected:
            self.set_db_path(selected)

    @Slot()
    def _on_selection_changed(self) -> None:
        row = self.file_table.currentRow()
        if 0 <= row < len(self._files):
            self.preview_file(self._files[row])

    @Slot()
    def _on_analyze_selected(self) -> None:
        row = self.file_table.currentRow()
        if not (0 <= row < len(self._files)):
            self._set_guidance("먼저 분석할 이미지를 목록에서 선택하세요.", is_error=True)
            return
        self.analyze_single_file(self._files[row], save_to_db=True)

    @Slot(int, int, str)
    def _on_batch_progress(self, current: int, total: int, filename: str) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(current)
        self.batch_status_label.setText(f"진행 중 ({current}/{total}): {filename}")

    @Slot(object, str)
    def _on_batch_item_finished(self, result_obj: object, source_path: str) -> None:
        if isinstance(result_obj, AnalysisResult):
            self._update_table_row(source_path, result_obj)

    @Slot(str)
    def _on_batch_error(self, message: str) -> None:
        self._set_guidance(f"일괄 처리 중 예외가 발생했습니다: {message}", is_error=True)

    @Slot(int, int, bool)
    def _on_batch_finished(self, ok_count: int, err_count: int, cancelled: bool) -> None:
        self.btn_batch_run.setEnabled(True)
        self.btn_analyze_one.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        status = "취소됨" if cancelled else "완료"
        summary = f"일괄 분석 {status}: 정상 {ok_count}건, 오류 {err_count}건"
        self.batch_status_label.setText(summary)
        self._set_guidance(summary, is_error=(err_count > 0))
        self.db_updated.emit()

    @Slot()
    def _on_thread_cleaned(self) -> None:
        self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None


class AnalysisTab(QWidget):
    """Tab 2 (분석): engine/leaf/lighting controls, 3-pane views, metrics, and 9 QC badges."""

    record_saved = Signal()
    engine_changed = Signal(str)
    leaf_method_changed = Signal(str)

    def __init__(
        self,
        profile: RuleProfile,
        db_path: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._profile = profile
        self._db_path = Path(db_path)

        self._base_rgb: np.ndarray | None = None
        self._base_file_path: str = "memory://image.png"
        self._base_sha256: str = ""
        self._base_decode_ms: float = 0.0

        self._orig_result: AnalysisResult | None = None
        self._orig_masks: MaskTriplet | None = None
        self._current_result: AnalysisResult | None = None
        self._current_masks: MaskTriplet | None = None
        self._delta_pp: float | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Controls row
        controls = QHBoxLayout()
        controls.addWidget(QLabel("엔진:", self))
        self.engine_combo = QComboBox(self)
        for key, label in ENGINE_LABELS.items():
            self.engine_combo.addItem(label, key)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        controls.addWidget(self.engine_combo)

        controls.addSpacing(8)
        controls.addWidget(QLabel("잎 분할:", self))
        self.leaf_combo = QComboBox(self)
        for method in ("border_mad16", "lab_chroma_otsu", "exg_exr"):
            self.leaf_combo.addItem(method, method)
        self.leaf_combo.currentIndexChanged.connect(self._on_params_changed)
        controls.addWidget(self.leaf_combo)

        controls.addSpacing(8)
        controls.addWidget(QLabel("조명 스위치:", self))
        self.lighting_combo = QComboBox(self)
        for mode in LIGHTING_MODES:
            self.lighting_combo.addItem(LIGHTING_LABELS[mode], mode)
        self.lighting_combo.currentIndexChanged.connect(self._on_lighting_changed)
        controls.addWidget(self.lighting_combo)

        controls.addSpacing(8)
        controls.addWidget(QLabel("오버레이 불투명도:", self))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.opacity_slider.setRange(10, 90)
        self.opacity_slider.setValue(45)
        self.opacity_slider.setFixedWidth(100)
        self.opacity_slider.valueChanged.connect(self._refresh_visuals)
        controls.addWidget(self.opacity_slider)

        self.btn_save_db = QPushButton("현재 결과 DB 저장", self)
        self.btn_save_db.clicked.connect(self.save_current_result)
        controls.addWidget(self.btn_save_db)
        controls.addStretch(1)
        root.addLayout(controls)

        # Engine / lighting inline notice
        self.notice_label = QLabel("", self)
        self.notice_label.setWordWrap(True)
        self.notice_label.setVisible(False)
        root.addWidget(self.notice_label)

        # Side-by-side 3 image views
        views_layout = QHBoxLayout()
        views_layout.setSpacing(8)
        self.canvas_original = ImageCanvas(
            "원본 / 적용 조명",
            subtitle="선택한 조명 조건의 작업 해상도 이미지",
            parent=self,
        )
        self.canvas_overlay = ImageCanvas(
            "접근성 오버레이 (색각 안전)",
            subtitle="잎 윤곽선(청록) + 병반 윤곽·대각 빗금(주황/황색)",
            parent=self,
        )
        self.canvas_diff = ImageCanvas(
            "불일치 맵 (원본 vs 현재 조건)",
            subtitle="일치(초록) / 원본만(파랑) / 현재조건만(주황)",
            parent=self,
        )
        views_layout.addWidget(self.canvas_original, stretch=1)
        views_layout.addWidget(self.canvas_overlay, stretch=1)
        views_layout.addWidget(self.canvas_diff, stretch=1)
        root.addLayout(views_layout, stretch=1)

        # Metrics + QC strip
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        metrics_box = QGroupBox("정량 지표", self)
        metrics_grid = QGridLayout(metrics_box)
        self.lbl_ratio = QLabel("-", self)
        self.lbl_ratio.setObjectName("metricHighlight")
        self.lbl_range = QLabel("-", self)
        self.lbl_delta = QLabel("-", self)
        self.lbl_grade = QLabel("-", self)
        self.lbl_grade.setObjectName("metricHighlight")
        self.lbl_count = QLabel("-", self)
        self.lbl_pixels = QLabel("-", self)
        self.lbl_timing = QLabel("-", self)

        metrics_grid.addWidget(QLabel("병반 면적 비율 (ratio_pct):", self), 0, 0)
        metrics_grid.addWidget(self.lbl_ratio, 0, 1)
        metrics_grid.addWidget(QLabel("민감도 구간 (lo ~ hi):", self), 0, 2)
        metrics_grid.addWidget(self.lbl_range, 0, 3)

        metrics_grid.addWidget(QLabel("등급 (G0~G4):", self), 1, 0)
        metrics_grid.addWidget(self.lbl_grade, 1, 1)
        metrics_grid.addWidget(QLabel("원본 대비 변화 (Δ %p):", self), 1, 2)
        metrics_grid.addWidget(self.lbl_delta, 1, 3)

        metrics_grid.addWidget(QLabel("병반 개수 (lesion_count):", self), 2, 0)
        metrics_grid.addWidget(self.lbl_count, 2, 1)
        metrics_grid.addWidget(QLabel("픽셀 수 (leaf / lesion):", self), 2, 2)
        metrics_grid.addWidget(self.lbl_pixels, 2, 3)

        metrics_grid.addWidget(QLabel("처리 시간 (analyze / decode):", self), 3, 0)
        metrics_grid.addWidget(self.lbl_timing, 3, 1, 1, 3)
        bottom.addWidget(metrics_box, stretch=3)

        qc_box = QGroupBox("QC 품질 경고 배지 (9종)", self)
        qc_layout = QVBoxLayout(qc_box)
        self.qc_strip = QcBadgeStrip(self)
        qc_layout.addWidget(self.qc_strip)
        bottom.addWidget(qc_box, stretch=2)

        root.addLayout(bottom)

    @property
    def current_result(self) -> AnalysisResult | None:
        return self._current_result

    @property
    def original_result(self) -> AnalysisResult | None:
        return self._orig_result

    @property
    def delta_pp(self) -> float | None:
        return self._delta_pp

    @property
    def active_engine(self) -> str:
        return str(self.engine_combo.currentData())

    @property
    def active_lighting(self) -> str:
        return str(self.lighting_combo.currentData())

    @property
    def active_leaf_method(self) -> str:
        return str(self.leaf_combo.currentData())

    def set_db_path(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    def set_lighting_mode(self, mode: str) -> None:
        """Switch lighting mode programmatically and immediately re-analyze."""
        idx = self.lighting_combo.findData(mode)
        if idx < 0:
            raise ValueError(f"Unknown lighting mode '{mode}'")
        if self.lighting_combo.currentIndex() != idx:
            self.lighting_combo.setCurrentIndex(idx)
        else:
            self._reanalyze_for_lighting()

    def set_leaf_method(self, method: str) -> None:
        """Switch leaf segmentation method programmatically."""
        idx = self.leaf_combo.findData(method)
        if idx < 0:
            raise ValueError(f"Unknown leaf_method '{method}'")
        if self.leaf_combo.currentIndex() != idx:
            self.leaf_combo.setCurrentIndex(idx)
        else:
            self._reanalyze_all()

    def set_engine(self, engine_name: str) -> None:
        """Switch engine selection programmatically."""
        idx = self.engine_combo.findData(engine_name)
        if idx < 0:
            raise ValueError(f"Unknown engine '{engine_name}'")
        self.engine_combo.setCurrentIndex(idx)

    def load_image_rgb(
        self,
        rgb: np.ndarray,
        *,
        file_path: str = "memory://image.png",
        file_sha256: str = "",
        decode_resize_ms: float = 0.0,
    ) -> AnalysisResult | None:
        """Load an sRGB image into Analysis tab and run baseline + active lighting analysis."""
        self._base_rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._base_file_path = file_path
        self._base_sha256 = file_sha256
        self._base_decode_ms = decode_resize_ms
        self._reanalyze_all()
        return self._current_result

    def save_current_result(self) -> bool:
        """Persist the currently displayed AnalysisResult into SQLite."""
        if self._current_result is None:
            self._show_notice("저장할 분석 결과가 없습니다. 먼저 이미지를 분석하세요.", is_warning=True)
            return False
        insert_results(self._db_path, [self._current_result.to_record_dict()])
        self._show_notice(
            f"SQLite DB에 저장되었습니다 (result_id={self._current_result.result_id}).",
            is_warning=False,
        )
        self.record_saved.emit()
        return True

    def _reanalyze_all(self) -> None:
        if self._base_rgb is None:
            return
        engine = self.active_engine
        try:
            runner = build_engine_runner(engine, self._profile)
        except NotImplementedError as exc:
            self._show_notice(str(exc), is_warning=True)
            return

        self._clear_notice()
        orig_res, orig_masks = runner(
            self._base_rgb,
            file_path=self._base_file_path,
            file_sha256=self._base_sha256,
            condition="original",
            leaf_method=self.active_leaf_method,
            decode_resize_ms=self._base_decode_ms,
        )
        self._orig_result = orig_res
        self._orig_masks = orig_masks
        self._reanalyze_for_lighting()

    def _reanalyze_for_lighting(self) -> None:
        if self._base_rgb is None:
            return
        if self._orig_result is None or self._orig_masks is None:
            self._reanalyze_all()
            return

        engine = self.active_engine
        try:
            runner = build_engine_runner(engine, self._profile)
        except NotImplementedError as exc:
            self._show_notice(str(exc), is_warning=True)
            return

        self._clear_notice()
        mode = self.active_lighting
        if mode == "original":
            self._current_result = self._orig_result
            self._current_masks = self._orig_masks
        else:
            lit_rgb = apply_lighting_mode(self._base_rgb, mode)
            res, masks = runner(
                lit_rgb,
                file_path=self._base_file_path,
                condition=mode,
                leaf_method=self.active_leaf_method,
                decode_resize_ms=self._base_decode_ms,
            )
            self._current_result = res
            self._current_masks = masks

        self._update_metrics()
        self._refresh_visuals()

    def _update_metrics(self) -> None:
        res = self._current_result
        orig = self._orig_result
        if res is None:
            return

        if res.ratio_pct is not None:
            self.lbl_ratio.setText(f"{res.ratio_pct:.2f} %")
        else:
            self.lbl_ratio.setText(f"- ({res.status})")

        if res.ratio_lo is not None and res.ratio_hi is not None:
            self.lbl_range.setText(f"{res.ratio_lo:.2f}% ~ {res.ratio_hi:.2f}%")
        else:
            self.lbl_range.setText("-")

        if res.ratio_pct is not None and orig is not None and orig.ratio_pct is not None:
            self._delta_pp = round(res.ratio_pct - orig.ratio_pct, 4)
            sign = "+" if self._delta_pp > 0 else ""
            if self.active_lighting == "original":
                self.lbl_delta.setText("0.00 %p (원본 기준)")
            else:
                self.lbl_delta.setText(
                    f"{sign}{self._delta_pp:.2f} %p "
                    f"(원본 {orig.ratio_pct:.2f}% → {LIGHTING_LABELS[self.active_lighting]})"
                )
        else:
            self._delta_pp = None
            self.lbl_delta.setText("비교 불가")

        self.lbl_grade.setText(res.grade if res.grade is not None else f"- ({res.status})")
        self.lbl_count.setText(f"{res.lesion_count} 개")
        self.lbl_pixels.setText(f"leaf {res.leaf_px:,} px / lesion {res.lesion_px:,} px")
        decode_ms = float(res.extra.get("decode_resize_ms", 0.0))  # type: ignore[arg-type]
        self.lbl_timing.setText(
            f"분석 {res.analyze_ms:.2f} ms | 디코드·리사이즈 {decode_ms:.2f} ms "
            f"| 작업 크기 {res.work_w}x{res.work_h}"
        )
        self.qc_strip.set_active_flags(res.qc_flags)

    @Slot()
    def _refresh_visuals(self) -> None:
        if self._current_masks is None or self._orig_masks is None:
            return
        work_rgb, leaf_mask, lesion_mask = self._current_masks
        orig_work_rgb, _, orig_lesion_mask = self._orig_masks
        opacity = float(self.opacity_slider.value()) / 100.0

        overlay_rgb = render_accessible_overlay(
            work_rgb, leaf_mask, lesion_mask, opacity=opacity
        )
        diff_rgb = render_diff_map(orig_work_rgb, orig_lesion_mask, lesion_mask)

        mode_label = LIGHTING_LABELS.get(self.active_lighting, self.active_lighting)
        self.canvas_original.set_rgb(
            work_rgb,
            subtitle=f"{self._base_file_path} | 조명: {mode_label} | 분할: {self.active_leaf_method}",
        )
        self.canvas_overlay.set_rgb(
            overlay_rgb,
            subtitle=f"잎 윤곽선(청록) + 병반 윤곽·대각 빗금 (불투명도 {int(opacity * 100)}%)",
        )
        self.canvas_diff.set_rgb(
            diff_rgb,
            subtitle=f"일치(초록) / 원본만(파랑) / {mode_label}만(주황)",
        )

    def _show_notice(self, text: str, *, is_warning: bool) -> None:
        self.notice_label.setText(text)
        self.notice_label.setVisible(True)
        if is_warning:
            self.notice_label.setStyleSheet(
                "QLabel { background-color: #fffbeb; color: #92400e; "
                "border: 1px solid #fcd34d; border-radius: 4px; padding: 6px 10px; }"
            )
        else:
            self.notice_label.setStyleSheet(
                "QLabel { background-color: #eff6ff; color: #1e40af; "
                "border: 1px solid #bfdbfe; border-radius: 4px; padding: 6px 10px; }"
            )

    def _clear_notice(self) -> None:
        self.notice_label.setText("")
        self.notice_label.setVisible(False)

    @Slot()
    def _on_engine_changed(self) -> None:
        engine = self.active_engine
        self.engine_changed.emit(engine)
        try:
            build_engine_runner(engine, self._profile)
        except NotImplementedError as exc:
            self._show_notice(str(exc), is_warning=True)
            return
        self._clear_notice()
        self._reanalyze_all()

    @Slot()
    def _on_params_changed(self) -> None:
        self.leaf_method_changed.emit(self.active_leaf_method)
        self._reanalyze_all()

    @Slot()
    def _on_lighting_changed(self) -> None:
        self._reanalyze_for_lighting()


class ComparisonPanel(QGroupBox):
    """Side-by-side 2-record comparison panel for the History tab."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("2건 나란히 비교", parent)
        self._last_diff: dict[str, object] = {}

        layout = QVBoxLayout(self)
        self.summary_label = QLabel(
            "이력 표에서 정확히 2건을 선택한 뒤 [2건 나란히 비교] 버튼을 누르세요.", self
        )
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.table = QTableWidget(8, 4, self)
        self.table.setHorizontalHeaderLabels(["항목", "레코드 A", "레코드 B", "차이 (B - A)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMaximumHeight(240)
        layout.addWidget(self.table)

    @property
    def last_diff(self) -> dict[str, object]:
        return dict(self._last_diff)

    def set_comparison(
        self,
        row_a: dict[str, object],
        row_b: dict[str, object],
    ) -> dict[str, object]:
        """Compute and display side-by-side metrics between two 32-column records."""
        ra = row_a.get("ratio_pct")
        rb = row_b.get("ratio_pct")
        ratio_diff: float | None = None
        if isinstance(ra, (int, float)) and isinstance(rb, (int, float)):
            ratio_diff = round(float(rb) - float(ra), 4)
            ratio_diff_txt = f"{ratio_diff:+.4f} %p"
        else:
            ratio_diff_txt = "비교 불가"

        ga = row_a.get("grade") or "-"
        gb = row_b.get("grade") or "-"
        grade_diff_txt = "동일" if ga == gb else f"{ga} → {gb}"

        ca = int(row_a.get("lesion_count") or 0)
        cb = int(row_b.get("lesion_count") or 0)
        count_diff = cb - ca

        ta = float(row_a.get("analyze_ms") or 0.0)
        tb = float(row_b.get("analyze_ms") or 0.0)
        timing_diff = round(tb - ta, 3)

        qc_a = {f for f in str(row_a.get("qc_flags") or "").split(",") if f}
        qc_b = {f for f in str(row_b.get("qc_flags") or "").split(",") if f}
        added_qc = sorted(qc_b - qc_a)
        removed_qc = sorted(qc_a - qc_b)
        if not added_qc and not removed_qc:
            qc_diff_txt = "동일"
        else:
            parts: list[str] = []
            if added_qc:
                parts.append(f"+{','.join(added_qc)}")
            if removed_qc:
                parts.append(f"-{','.join(removed_qc)}")
            qc_diff_txt = " / ".join(parts)

        rows = [
            ("파일 / 조건", f"{row_a.get('file_path')} ({row_a.get('condition')})",
             f"{row_b.get('file_path')} ({row_b.get('condition')})",
             f"{row_a.get('result_id')} vs {row_b.get('result_id')}"),
            ("상태 / 엔진", f"{row_a.get('status')} / {row_a.get('engine')}",
             f"{row_b.get('status')} / {row_b.get('engine')}",
             "동일" if row_a.get("engine") == row_b.get("engine") else "엔진 상이"),
            ("병반 비율 (%)", f"{ra:.4f}%" if isinstance(ra, (int, float)) else "-",
             f"{rb:.4f}%" if isinstance(rb, (int, float)) else "-", ratio_diff_txt),
            ("등급", str(ga), str(gb), grade_diff_txt),
            ("병반 개수", str(ca), str(cb), f"{count_diff:+d}"),
            ("QC 플래그", ",".join(sorted(qc_a)) or "(없음)",
             ",".join(sorted(qc_b)) or "(없음)", qc_diff_txt),
            ("분석 시간 (ms)", f"{ta:.3f}", f"{tb:.3f}", f"{timing_diff:+.3f} ms"),
            ("잎 / 병반 px", f"{row_a.get('leaf_px')} / {row_a.get('lesion_px')}",
             f"{row_b.get('leaf_px')} / {row_b.get('lesion_px')}",
             f"leaf {int(row_b.get('leaf_px') or 0) - int(row_a.get('leaf_px') or 0):+d} px"),
        ]
        self.table.setRowCount(len(rows))
        for r_idx, (name, va, vb, vd) in enumerate(rows):
            self.table.setItem(r_idx, 0, QTableWidgetItem(name))
            self.table.setItem(r_idx, 1, QTableWidgetItem(va))
            self.table.setItem(r_idx, 2, QTableWidgetItem(vb))
            self.table.setItem(r_idx, 3, QTableWidgetItem(vd))

        self.summary_label.setText(
            f"비교 완료: A({row_a.get('result_id')}) vs B({row_b.get('result_id')}) | "
            f"비율 차이 {ratio_diff_txt}, 등급 {grade_diff_txt}, 시간 차이 {timing_diff:+.3f} ms"
        )
        self._last_diff = {
            "result_id_a": row_a.get("result_id"),
            "result_id_b": row_b.get("result_id"),
            "ratio_diff_pp": ratio_diff,
            "grade_a": ga,
            "grade_b": gb,
            "lesion_count_diff": count_diff,
            "qc_added": added_qc,
            "qc_removed": removed_qc,
            "timing_diff_ms": timing_diff,
        }
        return self.last_diff


class HistoryTab(QWidget):
    """Tab 3 (이력): 32-column SQLite viewer, filters, 2-row comparison, CSV/SQLite export."""

    def __init__(self, db_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._db_path = Path(db_path)
        self._all_rows: list[dict[str, object]] = []
        self._filtered_rows: list[dict[str, object]] = []

        self._build_ui()
        self.reload()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Filter bar
        flt = QHBoxLayout()
        flt.addWidget(QLabel("상태:", self))
        self.status_filter = QComboBox(self)
        self.status_filter.addItems(["전체", "ok", "no_leaf", "error"])
        self.status_filter.currentIndexChanged.connect(self.apply_filters)
        flt.addWidget(self.status_filter)

        flt.addWidget(QLabel("등급:", self))
        self.grade_filter = QComboBox(self)
        self.grade_filter.addItems(["전체", *GRADE_LABELS, "(없음)"])
        self.grade_filter.currentIndexChanged.connect(self.apply_filters)
        flt.addWidget(self.grade_filter)

        flt.addWidget(QLabel("엔진:", self))
        self.engine_filter = QComboBox(self)
        self.engine_filter.addItems(["전체", *ENGINES])
        self.engine_filter.currentIndexChanged.connect(self.apply_filters)
        flt.addWidget(self.engine_filter)

        flt.addWidget(QLabel("QC 포함:", self))
        self.qc_filter_edit = QLineEdit(self)
        self.qc_filter_edit.setPlaceholderText("예: BLUR, SPECULAR")
        self.qc_filter_edit.textChanged.connect(self.apply_filters)
        flt.addWidget(self.qc_filter_edit, stretch=1)

        self.btn_refresh = QPushButton("새로고침", self)
        self.btn_refresh.clicked.connect(self.reload)
        flt.addWidget(self.btn_refresh)
        root.addLayout(flt)

        # Action bar: 2-row compare + export
        actions = QHBoxLayout()
        self.btn_compare = QPushButton("2건 나란히 비교", self)
        self.btn_compare.clicked.connect(self.compare_selected_rows)
        actions.addWidget(self.btn_compare)

        actions.addSpacing(12)
        self.spreadsheet_safe_cb = QCheckBox("스프레드시트 안전 인용 (spreadsheet_safe)", self)
        self.spreadsheet_safe_cb.setChecked(True)
        actions.addWidget(self.spreadsheet_safe_cb)

        self.btn_export_csv = QPushButton("CSV 내보내기", self)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        actions.addWidget(self.btn_export_csv)

        self.btn_export_sqlite = QPushButton("SQLite 사본 내보내기", self)
        self.btn_export_sqlite.clicked.connect(self._on_export_sqlite)
        actions.addWidget(self.btn_export_sqlite)

        actions.addStretch(1)
        self.status_label = QLabel("0건", self)
        actions.addWidget(self.status_label)
        root.addLayout(actions)

        # 32-column SQLite table
        self.table = QTableWidget(0, len(COLS), self)
        self.table.setHorizontalHeaderLabels(list(COLS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, stretch=1)

        # Side-by-side comparison panel
        self.comparison_panel = ComparisonPanel(self)
        root.addWidget(self.comparison_panel)

    @property
    def filtered_rows(self) -> list[dict[str, object]]:
        return list(self._filtered_rows)

    def set_db_path(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self.reload()

    def reload(self) -> int:
        """Reload all 32-column records from SQLite and reapply filters."""
        if self._db_path.is_file():
            self._all_rows = fetch_results(self._db_path)
        else:
            init_db(self._db_path)
            self._all_rows = []
        self.apply_filters()
        return len(self._all_rows)

    @Slot()
    def apply_filters(self) -> None:
        """Filter loaded rows by status, grade, engine, and qc_flags substring."""
        st_flt = self.status_filter.currentText()
        gr_flt = self.grade_filter.currentText()
        en_flt = self.engine_filter.currentText()
        qc_sub = self.qc_filter_edit.text().strip().upper()

        filtered: list[dict[str, object]] = []
        for row in self._all_rows:
            if st_flt != "전체" and str(row.get("status") or "") != st_flt:
                continue
            grade_val = row.get("grade")
            if gr_flt == "(없음)":
                if grade_val not in (None, ""):
                    continue
            elif gr_flt != "전체" and str(grade_val or "") != gr_flt:
                continue
            if en_flt != "전체" and str(row.get("engine") or "") != en_flt:
                continue
            if qc_sub and qc_sub not in str(row.get("qc_flags") or "").upper():
                continue
            filtered.append(row)

        self._filtered_rows = filtered
        self._populate_table(filtered)
        self.status_label.setText(
            f"표시 {len(filtered)}건 / 전체 {len(self._all_rows)}건"
        )

    def _populate_table(self, rows: list[dict[str, object]]) -> None:
        self.table.setRowCount(len(rows))
        for r_idx, rec in enumerate(rows):
            for c_idx, col in enumerate(COLS):
                val = rec.get(col)
                txt = "" if val is None else str(val)
                self.table.setItem(r_idx, c_idx, QTableWidgetItem(txt))

    def selected_row_indices(self) -> list[int]:
        """Return sorted unique row indices currently selected in the history table."""
        sel_model = self.table.selectionModel()
        if sel_model is None:
            return []
        return sorted({idx.row() for idx in sel_model.selectedIndexes()})

    def compare_rows(self, idx_a: int, idx_b: int) -> dict[str, object]:
        """Compare two filtered rows by table index and update comparison panel."""
        if not (0 <= idx_a < len(self._filtered_rows)) or not (
            0 <= idx_b < len(self._filtered_rows)
        ):
            raise IndexError("Row indices out of range for filtered history rows.")
        return self.comparison_panel.set_comparison(
            self._filtered_rows[idx_a], self._filtered_rows[idx_b]
        )

    @Slot()
    def compare_selected_rows(self) -> dict[str, object] | None:
        """Compare exactly 2 selected rows from the table."""
        indices = self.selected_row_indices()
        if len(indices) != 2:
            self.comparison_panel.summary_label.setText(
                f"정확히 2건을 선택해야 비교할 수 있습니다 (현재 {len(indices)}건 선택됨)."
            )
            return None
        return self.compare_rows(indices[0], indices[1])

    def export_filtered_csv(
        self,
        csv_path: str | Path,
        *,
        spreadsheet_safe: bool | None = None,
    ) -> int:
        """Write currently filtered rows to UTF-8 BOM-free CSV."""
        safe = (
            self.spreadsheet_safe_cb.isChecked()
            if spreadsheet_safe is None
            else spreadsheet_safe
        )
        count = write_csv(csv_path, self._filtered_rows, spreadsheet_safe=safe)
        self.status_label.setText(f"CSV 내보내기 완료 ({count}건): {Path(csv_path).name}")
        return count

    def export_filtered_sqlite(self, sqlite_path: str | Path) -> int:
        """Write currently filtered rows into a standalone SQLite database copy."""
        target = Path(sqlite_path)
        if target.exists() and target.resolve() != self._db_path.resolve():
            target.unlink()
        count = insert_results(target, self._filtered_rows)
        self.status_label.setText(f"SQLite 사본 저장 완료 ({count}건): {target.name}")
        return count

    @Slot()
    def _on_export_csv(self) -> None:
        out_path, _ = QFileDialog.getSaveFileName(
            self, "필터 결과 CSV 내보내기", "leaftrace_export.csv", "CSV (*.csv)"
        )
        if out_path:
            self.export_filtered_csv(out_path)

    @Slot()
    def _on_export_sqlite(self) -> None:
        out_path, _ = QFileDialog.getSaveFileName(
            self, "필터 결과 SQLite 사본 저장", "leaftrace_copy.sqlite", "SQLite (*.sqlite *.db)"
        )
        if out_path:
            self.export_filtered_sqlite(out_path)


class EnvironmentTab(QWidget):
    """Tab 4 (환경): profile/engine/runtime metadata, DS-11 self-check, and disclaimer."""

    def __init__(
        self,
        profile: RuleProfile,
        db_path: Path,
        active_engine: str = "python_rule",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._profile = profile
        self._db_path = Path(db_path)
        self._active_engine = active_engine
        self._last_check: DS11CheckSummary | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Environment metadata
        meta_box = QGroupBox("실행 환경 및 보정 프로파일 정보", self)
        form = QFormLayout(meta_box)

        self.lbl_profile_ver = QLabel(self._profile.version, self)
        self.lbl_params_hash = QLabel(self._profile.params_hash, self)
        self.lbl_engine = QLabel(self._active_engine, self)
        self.lbl_model_sha = QLabel("None (Phase 4 연결 예정)", self)
        self.lbl_db_path = QLabel(str(self._db_path), self)
        self.lbl_python_ver = QLabel(platform.python_version(), self)
        self.lbl_pyside_ver = QLabel(PySide6.__version__, self)
        self.lbl_numpy_ver = QLabel(np.__version__, self)
        self.lbl_cv2_ver = QLabel(cv2.__version__, self)
        self.lbl_pil_ver = QLabel(PIL.__version__, self)

        form.addRow("프로파일 버전 (profile.version):", self.lbl_profile_ver)
        form.addRow("파라미터 해시 (params_hash):", self.lbl_params_hash)
        form.addRow("활성 엔진 (engine):", self.lbl_engine)
        form.addRow("모델 SHA (model_sha):", self.lbl_model_sha)
        form.addRow("SQLite DB 경로:", self.lbl_db_path)
        form.addRow("Python 버전:", self.lbl_python_ver)
        form.addRow("PySide6 버전:", self.lbl_pyside_ver)
        form.addRow("NumPy 버전:", self.lbl_numpy_ver)
        form.addRow("OpenCV 버전:", self.lbl_cv2_ver)
        form.addRow("Pillow 버전:", self.lbl_pil_ver)
        root.addWidget(meta_box)

        # DS-11 55-case self-check
        check_box = QGroupBox("DS-11 합성 55건 자가 점검", self)
        check_layout = QVBoxLayout(check_box)

        top_row = QHBoxLayout()
        self.btn_ds11_check = QPushButton("DS-11 자가 점검 실행", self)
        self.btn_ds11_check.clicked.connect(self.run_self_check)
        top_row.addWidget(self.btn_ds11_check)

        self.ds11_status_label = QLabel("아직 실행되지 않았습니다.", self)
        top_row.addWidget(self.ds11_status_label, stretch=1)
        check_layout.addLayout(top_row)

        self.ds11_log = QTextEdit(self)
        self.ds11_log.setReadOnly(True)
        self.ds11_log.setMaximumHeight(140)
        self.ds11_log.setPlaceholderText(
            "자가 점검을 실행하면 55건(base 13 + variant 36 + qc 6)의 PASS/FAIL 요약이 표시됩니다."
        )
        check_layout.addWidget(self.ds11_log)
        root.addWidget(check_box)

        # Full NON_DIAGNOSTIC_V1 disclaimer
        disc_box = QGroupBox(f"비진단 고지 전문 ({DISCLAIMER_CODE})", self)
        disc_layout = QVBoxLayout(disc_box)
        self.disclaimer_text = QTextEdit(self)
        self.disclaimer_text.setReadOnly(True)
        self.disclaimer_text.setPlainText(DISCLAIMER_FULL)
        disc_layout.addWidget(self.disclaimer_text)
        root.addWidget(disc_box, stretch=1)

    @property
    def last_check(self) -> DS11CheckSummary | None:
        return self._last_check

    def set_db_path(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self.lbl_db_path.setText(str(self._db_path))

    def set_active_engine(self, engine_name: str) -> None:
        self._active_engine = engine_name
        self.lbl_engine.setText(engine_name)
        if engine_name == "python_rule":
            self.lbl_model_sha.setText("None (규칙 엔진 / Phase 4 모델 미사용)")
        else:
            self.lbl_model_sha.setText("None (Phase 4 연결 예정)")

    @Slot()
    def run_self_check(self) -> DS11CheckSummary:
        """Execute DS-11 55-case synthetic verification suite and render PASS/FAIL counts."""
        summary = run_ds11_self_check(self._profile)
        self._last_check = summary
        status_text = (
            f"PASS: {summary.passed} / {summary.total} | "
            f"FAIL: {summary.failed} (소요: {summary.elapsed_ms:.1f} ms)"
        )
        self.ds11_status_label.setText(status_text)

        cat_line = ", ".join(f"{k}: {v}건" for k, v in summary.category_counts.items())
        lines = [
            f"[DS-11 자가 점검 결과] {status_text}",
            f"범주 구성: {cat_line}",
            f"프로파일: {self._profile.version} ({self._profile.params_hash})",
        ]
        if summary.failures:
            lines.append("--- 실패 항목 ---")
            lines.extend(summary.failures)
        else:
            lines.append("모든 55개 합성 계약 테스트가 정상 통과했습니다.")
        self.ds11_log.setPlainText("\n".join(lines))
        return summary

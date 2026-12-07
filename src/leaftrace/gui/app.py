"""LeafTrace PySide6 4-screen desktop application entrypoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from leaftrace.constants import DISCLAIMER_CODE
from leaftrace.core.pipeline import load_profile
from leaftrace.core.types import AnalysisResult, RuleProfile
from leaftrace.gui.widgets import (
    AnalysisTab,
    DisclaimerBanner,
    EnvironmentTab,
    HistoryTab,
    InputTab,
)
from leaftrace.paths import work_root

DEFAULT_DB_PATH = work_root() / "leaftrace_gui.sqlite"

APP_STYLESHEET = """
QMainWindow {
    background-color: #f8fafc;
}
#disclaimerBanner {
    background-color: #fef3c7;
    border: 1px solid #f59e0b;
    border-radius: 6px;
}
#disclaimerBadge {
    background-color: #b45309;
    color: #ffffff;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 4px;
}
#disclaimerText {
    color: #78350f;
    font-weight: 600;
}
#imageCanvas {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
}
#canvasTitle {
    font-weight: 700;
    color: #0f172a;
}
#canvasSubtitle {
    color: #475569;
    font-size: 11px;
}
#canvasImage {
    background-color: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    color: #64748b;
}
#metricHighlight {
    font-weight: 700;
    font-size: 14px;
    color: #0f172a;
}
QGroupBox {
    font-weight: 600;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 8px;
    background-color: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    background-color: #f8fafc;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #334155;
    padding: 8px 18px;
    margin-right: 4px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #0f766e;
    color: #ffffff;
}
"""


class LeafTraceMainWindow(QMainWindow):
    """4-screen PySide6 desktop window for LeafTrace quantification."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        profile: RuleProfile | None = None,
        unet_model_path: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._profile = profile if profile is not None else load_profile()
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH

        self.setWindowTitle(
            f"LeafTrace — 잎 변색·병반 면적 정량 도구 ({DISCLAIMER_CODE})"
        )
        self.resize(1280, 840)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.disclaimer_banner = DisclaimerBanner(central)
        root.addWidget(self.disclaimer_banner)

        self.tabs = QTabWidget(central)
        self.input_tab = InputTab(self._profile, self._db_path, self.tabs)
        self.analysis_tab = AnalysisTab(
            self._profile, self._db_path, unet_model_path=unet_model_path, parent=self.tabs
        )
        self.history_tab = HistoryTab(self._db_path, self.tabs)
        self.environment_tab = EnvironmentTab(
            self._profile, self._db_path, active_engine="python_rule", parent=self.tabs
        )
        if self.analysis_tab.unet_model_sha:
            self.environment_tab.set_unet_model_info(
                str(self.analysis_tab.unet_model_path or ""),
                self.analysis_tab.unet_model_sha,
            )

        self.tabs.addTab(self.input_tab, "1. 입력")
        self.tabs.addTab(self.analysis_tab, "2. 분석")
        self.tabs.addTab(self.history_tab, "3. 이력")
        self.tabs.addTab(self.environment_tab, "4. 환경")
        root.addWidget(self.tabs, stretch=1)

        self.setCentralWidget(central)
        self.statusBar().showMessage(
            f"준비 완료 | 프로파일 {self._profile.version} ({self._profile.params_hash}) | {DISCLAIMER_CODE}"
        )

        self._connect_signals()

    @property
    def profile(self) -> RuleProfile:
        return self._profile

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect_signals(self) -> None:
        self.input_tab.single_analysis_ready.connect(self._on_single_analysis_ready)
        self.input_tab.db_updated.connect(self.history_tab.reload)
        self.input_tab.db_path_changed.connect(self._on_db_path_changed)

        self.analysis_tab.record_saved.connect(self.history_tab.reload)
        self.analysis_tab.engine_changed.connect(self.environment_tab.set_active_engine)
        self.analysis_tab.model_changed.connect(self.environment_tab.set_unet_model_info)
        self.analysis_tab.leaf_method_changed.connect(self.input_tab.set_leaf_method)

    @Slot(object, object, str)
    def _on_single_analysis_ready(
        self,
        rgb_obj: object,
        result_obj: object,
        source_path: str,
    ) -> None:
        if not isinstance(rgb_obj, np.ndarray) or not isinstance(result_obj, AnalysisResult):
            return
        decode_ms = float(result_obj.extra.get("decode_resize_ms", 0.0))  # type: ignore[arg-type]
        self.analysis_tab.load_image_rgb(
            rgb_obj,
            file_path=result_obj.file_path or Path(source_path).name,
            file_sha256=result_obj.file_sha256,
            decode_resize_ms=decode_ms,
        )
        self.statusBar().showMessage(
            f"분석 완료: {result_obj.file_path} | 상태 {result_obj.status} | 등급 {result_obj.grade or '-'}"
        )

    @Slot(str)
    def _on_db_path_changed(self, new_path: str) -> None:
        self._db_path = Path(new_path)
        self.analysis_tab.set_db_path(self._db_path)
        self.history_tab.set_db_path(self._db_path)
        self.environment_tab.set_db_path(self._db_path)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.input_tab.stop_worker(timeout_ms=None)
        super().closeEvent(event)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="leaftrace-gui",
        description="LeafTrace PySide6 desktop quantification application.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite database path for storing 32-column analysis records.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional calibration profile JSON path (defaults to profiles/tomato_v1.json).",
    )
    parser.add_argument(
        "--unet-model",
        type=Path,
        default=None,
        help="Optional Phase 4 U-Net ONNX model path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Launch the LeafTrace PySide6 desktop application."""
    args = _parse_args(argv)
    profile = load_profile(args.profile) if args.profile is not None else load_profile()

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    window = LeafTraceMainWindow(
        db_path=args.db, profile=profile, unet_model_path=args.unet_model
    )
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())

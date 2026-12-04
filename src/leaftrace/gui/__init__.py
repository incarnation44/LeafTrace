"""PySide6 4-screen desktop GUI package for LeafTrace."""
from __future__ import annotations

from typing import TYPE_CHECKING

from leaftrace.gui.overlays import (
    DEFAULT_UNET_MODEL_CANDIDATES,
    DISCLAIMER_FULL,
    DISCLAIMER_SHORT,
    LIGHTING_LABELS,
    LIGHTING_MODES,
    RIGHT_VIEW_LABELS,
    RIGHT_VIEW_MODES,
    analyze_with_masks,
    apply_lighting_mode,
    build_engine_runner,
    render_accessible_overlay,
    render_confidence_map,
    render_diff_map,
    resolve_default_unet_model,
    run_ds11_self_check,
)

if TYPE_CHECKING:
    from leaftrace.gui.app import DEFAULT_DB_PATH, LeafTraceMainWindow, main

__all__ = [
    "DEFAULT_DB_PATH",
    "DEFAULT_UNET_MODEL_CANDIDATES",
    "DISCLAIMER_FULL",
    "DISCLAIMER_SHORT",
    "LIGHTING_LABELS",
    "LIGHTING_MODES",
    "RIGHT_VIEW_LABELS",
    "RIGHT_VIEW_MODES",
    "LeafTraceMainWindow",
    "analyze_with_masks",
    "apply_lighting_mode",
    "build_engine_runner",
    "main",
    "render_accessible_overlay",
    "render_confidence_map",
    "render_diff_map",
    "resolve_default_unet_model",
    "run_ds11_self_check",
]

_LAZY_EXPORTS = {
    "DEFAULT_DB_PATH": ("leaftrace.gui.app", "DEFAULT_DB_PATH"),
    "LeafTraceMainWindow": ("leaftrace.gui.app", "LeafTraceMainWindow"),
    "main": ("leaftrace.gui.app", "main"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = __import__(mod_name, fromlist=[attr])
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

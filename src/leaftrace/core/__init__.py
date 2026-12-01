"""Deterministic core primitives and lazy pipeline exports."""
from __future__ import annotations

from typing import TYPE_CHECKING

from leaftrace.core.det_lab import cbrt4, rgb_to_lab
from leaftrace.core.int_area import resize_area_int, work_size

if TYPE_CHECKING:
    from leaftrace.core.pipeline import analyze_image, analyze_rgb_array, load_profile
    from leaftrace.core.types import AnalysisResult, LoadedImage, RuleProfile

__all__ = [
    "AnalysisResult",
    "LoadedImage",
    "RuleProfile",
    "analyze_image",
    "analyze_rgb_array",
    "cbrt4",
    "load_profile",
    "resize_area_int",
    "rgb_to_lab",
    "work_size",
]

_LAZY_EXPORTS = {
    "analyze_image": ("leaftrace.core.pipeline", "analyze_image"),
    "analyze_rgb_array": ("leaftrace.core.pipeline", "analyze_rgb_array"),
    "load_profile": ("leaftrace.core.pipeline", "load_profile"),
    "AnalysisResult": ("leaftrace.core.types", "AnalysisResult"),
    "LoadedImage": ("leaftrace.core.types", "LoadedImage"),
    "RuleProfile": ("leaftrace.core.types", "RuleProfile"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = __import__(mod_name, fromlist=[attr])
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

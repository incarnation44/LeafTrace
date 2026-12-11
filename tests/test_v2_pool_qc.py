"""v2 pool QC filter: keep labelled classes, drop retake photos."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "v2" / "pool_qc_filter.py"


def _load():
    spec = importlib.util.spec_from_file_location("v2_pool_qc", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_decide():
    m = _load()
    assert m.decide("Tomato___Leaf_Mold", "ok", ()) == "no_label_definition"
    assert m.decide("Tomato___Bacterial_spot", "ok", ("BLUR", "GRADE_AMBIG")) == "keep"
    assert (
        m.decide("Tomato___Bacterial_spot", "ok", ("LEAF_TOUCHES_BORDER",))
        == "LEAF_TOUCHES_BORDER"
    )
    assert m.decide("Tomato___healthy", "ok", ("MULTI_LEAF",)) == "MULTI_LEAF"
    assert m.decide("Tomato___healthy", "no_leaf", ()) == "status_no_leaf"

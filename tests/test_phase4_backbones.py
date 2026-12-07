"""Backbone options of tools/phase4/train_unet_kaggle.py (no torch needed)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "tools" / "phase4" / "train_unet_kaggle.py"


def _trainer() -> Any:
    name = "phase4_train_unet_kaggle_backbones"
    spec = importlib.util.spec_from_file_location(name, TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_default_backbone_is_b1() -> None:
    m = _trainer()
    assert m.resolve_backbone() == ("unet", m.ENCODER_NAME)
    assert m.BACKBONE_PRESETS["b1"] == ("unet", "tu-tf_mobilenetv3_small_100")
    args = m.build_parser().parse_args([])
    assert args.backbone == "b1" and args.arch is None and args.encoder is None
    assert m.args_backbone(args) == ("unet", m.ENCODER_NAME)
    # Namespaces built by older callers (no backbone fields) stay B1.
    assert m.args_backbone(SimpleNamespace()) == ("unet", m.ENCODER_NAME)


def test_presets_use_known_arches() -> None:
    m = _trainer()
    for arch, encoder in m.BACKBONE_PRESETS.values():
        assert arch in m.ARCH_CLASSES
        assert encoder


def test_overrides_and_errors() -> None:
    m = _trainer()
    assert m.resolve_backbone("segformer_b0") == ("segformer", "mit_b0")
    assert m.resolve_backbone("b1", arch="unetplusplus") == ("unetplusplus", m.ENCODER_NAME)
    assert m.resolve_backbone("b1", encoder="tu-mobilenetv3_large_100") == (
        "unet",
        "tu-mobilenetv3_large_100",
    )
    with pytest.raises(ValueError):
        m.resolve_backbone("nope")
    with pytest.raises(ValueError):
        m.resolve_backbone("b1", arch="nope")
    with pytest.raises(SystemExit):
        m.build_parser().parse_args(["--backbone", "nope"])


def test_cli_parses_backbone_args() -> None:
    m = _trainer()
    args = m.build_parser().parse_args(
        ["--backbone", "unetpp_mnv3l", "--mode", "cost", "--cost-threads", "1,2"]
    )
    assert m.args_backbone(args) == ("unetplusplus", "tu-mobilenetv3_large_100")
    assert m.parse_thread_list(args.cost_threads) == (1, 2)


def test_encoder_weights_value() -> None:
    m = _trainer()
    assert m.encoder_weights_value(m.ENCODER_NAME, True) is True
    assert m.encoder_weights_value("mit_b0", True) == "imagenet"
    assert m.encoder_weights_value("mit_b0", False) is None


def test_checkpoint_backbone_defaults_to_b1() -> None:
    m = _trainer()
    assert m.checkpoint_backbone({}) == ("unet", m.ENCODER_NAME)
    assert m.checkpoint_backbone({"encoder": m.ENCODER_NAME}) == ("unet", m.ENCODER_NAME)
    assert m.checkpoint_backbone({"arch": "segformer", "encoder": "mit_b1"}) == (
        "segformer",
        "mit_b1",
    )


def test_build_model_passes_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _trainer()
    calls: list[tuple[str, str, object]] = []

    class _Fake:
        def __init__(self, cls: str) -> None:
            self.cls = cls

        def __call__(self, encoder: str, *, encoder_weights: object, **_kw: object) -> str:
            calls.append((self.cls, encoder, encoder_weights))
            return self.cls

    fake_smp = SimpleNamespace(**{name: _Fake(name) for name in m.ARCH_CLASSES.values()})
    monkeypatch.setattr(m, "_smp", lambda: fake_smp)
    assert m.build_model(pretrained=True) == "Unet"
    assert m.build_model(pretrained=True, arch="segformer", encoder="mit_b0") == "Segformer"
    assert m.build_model(pretrained=False, arch="unetplusplus") == "UnetPlusPlus"
    assert calls == [
        ("Unet", m.ENCODER_NAME, True),
        ("Segformer", "mit_b0", "imagenet"),
        ("UnetPlusPlus", m.ENCODER_NAME, None),
    ]
    with pytest.raises(ValueError):
        m.build_model(pretrained=False, arch="nope")


def test_cost_helpers() -> None:
    m = _trainer()
    assert m.parse_backbone_list("b1, segformer_b0,b1") == ("b1", "segformer_b0")
    with pytest.raises(ValueError):
        m.parse_backbone_list("b1,nope")
    with pytest.raises(ValueError):
        m.parse_thread_list("0")
    assert m.estimate_web_p95(20.0, 20.0) == m.B1_WEB_P95_MS
    assert m.estimate_web_p95(40.0, 20.0) == round(2 * m.B1_WEB_P95_MS, 1)
    with pytest.raises(ValueError):
        m.estimate_web_p95(1.0, 0.0)


def test_run_cost_uses_b1_row_regardless_of_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_cost must scale web P95 against the b1 row even when b1 is not listed first."""
    from contextlib import nullcontext

    import numpy as np

    m = _trainer()

    class _FakeParam:
        def numel(self) -> int:
            return 1000

    class _FakeOut:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> _FakeOut:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeModel:
        def eval(self) -> _FakeModel:
            return self

        def parameters(self) -> list[_FakeParam]:
            return [_FakeParam()]

        def __call__(self, _x: object) -> _FakeOut:
            return _FakeOut(np.zeros((1, 3, 256, 256), dtype=np.float32))

    class _FakeSession:
        def run(self, _outs: object, _feeds: object) -> list[np.ndarray]:
            return [np.zeros((1, 3, 256, 256), dtype=np.float32)]

    fake_torch = SimpleNamespace(
        __version__="fake",
        manual_seed=lambda _s: None,
        no_grad=lambda: nullcontext(),
        from_numpy=lambda arr: arr,
    )
    monkeypatch.setattr(m, "_torch", lambda: fake_torch)
    monkeypatch.setattr(m, "build_model", lambda **_kw: _FakeModel())
    monkeypatch.setattr(m, "count_macs", lambda _model: 1_000_000_000)

    def _fake_export(_model: object, out_path: Path) -> Path:
        out_path.write_bytes(b"fake-onnx")
        return out_path

    monkeypatch.setattr(m, "export_onnx", _fake_export)
    monkeypatch.setattr(m, "_ort_session", lambda _p: _FakeSession())
    monkeypatch.setattr(
        m,
        "benchmark_onnx",
        lambda path, **_kw: (
            {"p50_ms": 15.0, "p95_ms": 20.0}
            if Path(path).stem.endswith("_b1")
            else {"p50_ms": 30.0, "p95_ms": 40.0}
        ),
    )

    args = SimpleNamespace(
        out_dir=tmp_path,
        cost_backbones="unet_mnv3l,b1",
        cost_threads="1,4",
    )
    report = m.run_cost(args)
    by_name = {row["backbone"]: row for row in report["rows"]}
    assert by_name["b1"]["ratio_to_b1"] == 1.0
    assert by_name["b1"]["web_p95_est_ms"] == m.B1_WEB_P95_MS
    assert by_name["unet_mnv3l"]["ratio_to_b1"] == 2.0
    assert by_name["unet_mnv3l"]["web_p95_est_ms"] == round(2.0 * m.B1_WEB_P95_MS, 1)

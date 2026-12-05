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

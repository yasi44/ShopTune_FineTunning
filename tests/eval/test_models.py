"""Tests for HF adapter-path validation and SFT CLI selection."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from shoptune.eval.models import HFLocalModel, _read_adapter_config
from shoptune.eval.run import _create_model, _parse_cli_arguments
from shoptune.utils.config import load_config


def test_adapter_config_requires_an_existing_directory(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing"

    with pytest.raises(ValueError, match="existing directory"):
        _read_adapter_config(missing_path)


def test_adapter_config_requires_base_model_metadata(tmp_path: Path) -> None:
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="base_model_name_or_path"):
        _read_adapter_config(adapter_path)


def test_sft_cli_maps_adapter_path_and_preserves_windows_path(tmp_path: Path) -> None:
    adapter_path = str(tmp_path / "adapter folder")
    _, overrides = _parse_cli_arguments(["model=sft", f"adapter={adapter_path}"])
    config = load_config(overrides)

    assert OmegaConf.select(config, "model.backend") == "sft"
    assert OmegaConf.select(config, "model.adapter_path") == adapter_path.replace("\\", "/")


def test_valid_adapter_config_resolves_the_base_model(tmp_path: Path) -> None:
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )

    resolved_path, base_model = _read_adapter_config(adapter_path)

    assert resolved_path == adapter_path.resolve()
    assert base_model == "Qwen/Qwen2.5-0.5B-Instruct"


def test_hf_local_model_wraps_the_base_model_with_a_frozen_peft_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "test/base-model"}),
        encoding="utf-8",
    )
    base_model = SimpleNamespace(to=lambda _device: None, eval=lambda: None)
    peft_calls: list[tuple[object, str, bool]] = []

    class FakeTokenizer:
        pad_token = None
        eos_token = "eos"
        padding_side = "right"

        @classmethod
        def from_pretrained(cls, *_args: object, **_kwargs: object) -> object:
            return cls()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            return base_model

    class FakePeftModel:
        @staticmethod
        def from_pretrained(
            model: object,
            path: str,
            *,
            is_trainable: bool,
        ) -> object:
            peft_calls.append((model, path, is_trainable))
            return base_model

    torch_module = ModuleType("torch")
    torch_module.cuda = SimpleNamespace(is_available=lambda: False)
    transformers_module = ModuleType("transformers")
    transformers_module.AutoModelForCausalLM = FakeAutoModel
    transformers_module.AutoTokenizer = FakeTokenizer
    peft_module = ModuleType("peft")
    peft_module.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setitem(sys.modules, "peft", peft_module)
    config = OmegaConf.create(
        {
            "model": {
                "name": "ignored/configured-name",
                "adapter_path": str(adapter_path),
                "generation": {"max_new_tokens": 4},
                "device": "cpu",
            },
            "eval": {"batch_size": 1},
        }
    )

    model = HFLocalModel(config)

    assert model.model_name == "test/base-model"
    assert model._model is base_model
    assert peft_calls == [(base_model, str(adapter_path.resolve()), False)]


def test_sft_model_has_a_distinct_report_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    adapter_path = tmp_path / "run-123" / "adapter"
    model = SimpleNamespace(model_name="test/base-model", adapter_path=adapter_path)
    monkeypatch.setattr("shoptune.eval.run.HFLocalModel", lambda _config: model)
    config = OmegaConf.create(
        {
            "model": {
                "backend": "sft",
                "adapter_path": str(adapter_path),
                "name": "default-model",
            }
        }
    )

    assert _create_model(config) is model
    assert config.model.name == "test/base-model + LoRA (run-123)"

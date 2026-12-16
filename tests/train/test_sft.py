"""Tests for SFT formatting, configuration, hashing, and command-line wiring."""

from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf
from typer.testing import CliRunner

from shoptune.data.schemas import Example
from shoptune.train import sft
from shoptune.train.sft import (
    _build_training_arguments,
    _configuration_hash,
    _dataset_hash,
    _to_prompt_completion,
    app,
)
from shoptune.utils.config import load_config


def _example() -> Example:
    """Create one validated ShopTune record for pure formatting tests.

    Args:
        None.

    Returns:
        A valid Task A training example.

    Raises:
        None.

    Example:
        >>> _example().task
        'attribute_extraction'
    """
    return Example(
        id="item-1",
        task="attribute_extraction",
        system="Extract only stated attributes.",
        input="Title: Blue cotton shirt",
        output='{"brand": null, "color": "Blue"}',
        source="test",
        split="train",
        meta={},
    )


def test_prompt_completion_keeps_prompt_and_answer_separate() -> None:
    """Formatting separates context from assistant completion for loss masking.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If roles or message contents are placed in the wrong field.

    Example:
        See test implementation.
    """
    formatted = _to_prompt_completion(_example())

    assert formatted["prompt"] == [
        {"role": "system", "content": "Extract only stated attributes."},
        {"role": "user", "content": "Title: Blue cotton shirt"},
    ]
    assert formatted["completion"] == [
        {"role": "assistant", "content": '{"brand": null, "color": "Blue"}'}
    ]


def test_sft_arguments_enforce_effective_batch_and_completion_only_loss(
    tmp_path: Path,
) -> None:
    """Smoke overrides produce the requested schedule, batch, and masked loss.

    Args:
        tmp_path: Temporary checkpoint directory.

    Returns:
        None.

    Raises:
        AssertionError: If trainer arguments do not reflect the Hydra config.
        ValueError: If the configured effective batch invariant is broken.

    Example:
        See test implementation.
    """
    cfg = load_config(["mode=smoke"])
    args = _build_training_arguments(
        cfg,
        tmp_path / "checkpoints",
        world_size=1,
        use_bf16=False,
        num_training_examples=684,
    )

    assert args["gradient_accumulation_steps"] == 32
    assert args["per_device_train_batch_size"] == 1
    assert args["max_steps"] == 20
    assert args["lr_scheduler_type"] == "cosine"
    assert args["warmup_steps"] == 1
    assert args["eval_steps"] == 5
    assert args["completion_only_loss"] is True
    assert args["packing"] is True

    full_cfg = load_config(["mode=full"])
    full_args = _build_training_arguments(
        full_cfg,
        tmp_path / "full-checkpoints",
        world_size=1,
        use_bf16=False,
        num_training_examples=684,
    )
    assert full_args["warmup_steps"] == 2

    cfg.train.effective_batch_size = 16
    with pytest.raises(ValueError, match="effective batch size"):
        _build_training_arguments(
            cfg,
            tmp_path / "checkpoints",
            world_size=1,
            use_bf16=False,
            num_training_examples=684,
        )


def test_hashes_are_stable_and_sensitive_to_config_and_dataset_changes(
    tmp_path: Path,
) -> None:
    """Config and dataset hashes change when the values or file bytes change.

    Args:
        tmp_path: Temporary directory holding the test dataset files.

    Returns:
        None.

    Raises:
        AssertionError: If the hashes are unstable or ignore changed inputs.

    Example:
        See test implementation.
    """
    config = OmegaConf.create({"train": {"seed": 42}})
    first_config_hash = _configuration_hash(config)
    assert first_config_hash == _configuration_hash(config)
    config.train.seed = 43
    assert _configuration_hash(config) != first_config_hash

    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    train_path.write_text('{"id":"train"}\n', encoding="utf-8")
    val_path.write_text('{"id":"val"}\n', encoding="utf-8")
    first_dataset_hash = _dataset_hash((train_path, val_path))
    assert first_dataset_hash == _dataset_hash((train_path, val_path))

    val_path.write_text('{"id":"changed"}\n', encoding="utf-8")
    assert _dataset_hash((train_path, val_path)) != first_dataset_hash


def test_typer_cli_exposes_hydra_override_argument() -> None:
    """The SFT command can display help without importing model dependencies.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the CLI does not expose its override argument.

    Example:
        See test implementation.
    """
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Hydra overrides" in result.stdout
    assert "mode=smoke" in result.stdout


def test_typer_cli_passes_hydra_overrides_to_config_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI overrides reach the runner as the expected composed configuration.

    Args:
        monkeypatch: Pytest fixture used to replace model training.
        tmp_path: Temporary adapter path returned by the fake runner.

    Returns:
        None.

    Raises:
        AssertionError: If parsing or Hydra composition loses an override.

    Example:
        See test implementation.
    """
    captured: dict[str, object] = {}

    def fake_run_sft(cfg: DictConfig) -> Path:
        """Capture the composed settings without starting a model run."""
        captured["mode"] = cfg.mode.name
        captured["epochs"] = cfg.train.epochs
        return tmp_path

    monkeypatch.setattr(sft, "run_sft", fake_run_sft)
    result = CliRunner().invoke(app, ["mode=full", "train.epochs=2"])

    assert result.exit_code == 0
    assert captured == {"mode": "full", "epochs": 2}

"""Evaluate a base instruct model without task-specific examples or fine-tuning."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from shoptune.eval.models import TextModel
from shoptune.eval.run import _create_model, run_evaluation
from shoptune.utils.config import load_config


def select_base_model(config: DictConfig) -> str:
    """Set and return the configured base model for the selected smoke/full mode."""
    mode_name = OmegaConf.select(config, "mode.name")
    if not isinstance(mode_name, str) or mode_name not in {"smoke", "full"}:
        raise ValueError("Zero-shot evaluation requires mode.name to be 'smoke' or 'full'")

    base_models = OmegaConf.select(config, "model.zero_shot_base_models")
    if not isinstance(base_models, DictConfig):
        raise ValueError("Hydra config must define model.zero_shot_base_models")
    model_name = base_models.get(mode_name)
    if not isinstance(model_name, str) or not model_name:
        raise ValueError(f"No zero-shot base model is configured for mode {mode_name!r}")

    config.model.name = model_name
    return model_name


def run_zero_shot(
    config: DictConfig,
    *,
    model: TextModel | None = None,
    limit: int | None = None,
    reports_dir: str | Path = "reports/runs",
) -> dict[str, Any]:
    """Run the selected base instruct model through the shared evaluation runner."""
    select_base_model(config)
    active_model = model if model is not None else _create_model(config)
    return run_evaluation(config, active_model, limit=limit, reports_dir=reports_dir)


def _parse_cli_arguments(
    argv: Sequence[str] | None,
) -> tuple[int | None, list[str]]:
    parser = argparse.ArgumentParser(description="Evaluate a base instruct model zero-shot.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N split examples.")
    arguments, overrides = parser.parse_known_args(argv)
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a positive integer")
    return arguments.limit, overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Load Hydra overrides and launch zero-shot evaluation."""
    limit, overrides = _parse_cli_arguments(argv)
    config = load_config(overrides)
    run_zero_shot(config, limit=limit)


if __name__ == "__main__":
    main()

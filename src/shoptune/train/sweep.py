"""Run a validation-scored grid sweep for the SFT LoRA configuration.

The grid is managed by Optuna's GridSampler. Every trial trains from the same
seed, is evaluated only on ``val``, and contributes one weighted score to the
results CSV and MLflow.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from shoptune.train.sft import run_sft
from shoptune.train.tracking import start_run
from shoptune.utils.config import load_config

TASKS = ("attribute_extraction", "search_relevance", "grounded_qa")
MAIN_METRICS = {
    "attribute_extraction": "exact_match_rate",
    "search_relevance": "classification_on_valid_predictions.macro_f1",
    "grounded_qa": "faithfulness",
}
RANKS = (8, 16, 64)
LEARNING_RATES = (1e-4, 2e-4)
TASK_MIXES = ("equal", "weighted")
WEIGHTED_TASK_MIX = {
    "attribute_extraction": 2.0,
    "search_relevance": 1.0,
    "grounded_qa": 1.0,
}
DEFAULT_SCORE_WEIGHTS = {task: 1.0 for task in TASKS}
CSV_PATH = Path("reports/sweep/trials.csv")
CSV_FIELDS = (
    "trial",
    "rank",
    "learning_rate",
    "task_mix",
    "seed",
    "val_attribute_extraction_exact_match_rate",
    "val_search_relevance_macro_f1",
    "val_grounded_qa_faithfulness",
    "combined_score",
    "mlflow_run_id",
)


def generate_search_space() -> list[dict[str, Any]]:
    """Return all 12 unique parameter combinations in stable grid order."""
    return [
        {"rank": rank, "learning_rate": learning_rate, "task_mix": task_mix}
        for rank, learning_rate, task_mix in product(RANKS, LEARNING_RATES, TASK_MIXES)
    ]


def score_task_metrics(
    task_metrics: Mapping[str, Mapping[str, Any]],
    score_weights: Mapping[str, float],
) -> float:
    """Compute a normalized weighted mean of the three tasks' main metrics.

    Missing, non-finite, or negative weights are rejected. Each required metric
    must be present and finite so a trial cannot silently score only two tasks.
    """
    values: dict[str, float] = {}
    for task, metric_name in MAIN_METRICS.items():
        metric_value: Any = task_metrics.get(task)
        for component in metric_name.split("."):
            if not isinstance(metric_value, Mapping) or component not in metric_value:
                raise ValueError(f"Missing main metric {task}.{metric_name}")
            metric_value = metric_value[component]
        if isinstance(metric_value, bool) or not isinstance(metric_value, int | float):
            raise ValueError(f"Main metric {task}.{metric_name} must be numeric")
        numeric_value = float(metric_value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"Main metric {task}.{metric_name} must be finite")
        values[task] = numeric_value

    weights = {task: float(score_weights.get(task, 0.0)) for task in TASKS}
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Score weights must be finite and non-negative")
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("At least one score weight must be positive")
    return sum(values[task] * weights[task] for task in TASKS) / weight_sum


def _score_weights(cfg: DictConfig) -> dict[str, float]:
    configured = OmegaConf.select(cfg, "sweep.score_weights")
    if not isinstance(configured, Mapping):
        configured = OmegaConf.select(cfg, "train.task_mix_weights")
    source = configured if isinstance(configured, Mapping) else DEFAULT_SCORE_WEIGHTS
    weights = {task: float(source.get(task, 0.0)) for task in TASKS}
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("sweep.score_weights must be finite and non-negative")
    return weights


def _write_trial_rows(rows: Sequence[Mapping[str, Any]], path: Path = CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(
    cfg: DictConfig,
    *,
    max_trials: int | None = None,
    smoke: bool = False,
    reports_dir: str | Path = "reports/sweep",
) -> list[dict[str, Any]]:
    """Train and evaluate a bounded grid, returning the recorded trial rows."""
    try:
        import mlflow

        optuna = importlib.import_module("optuna")
    except ImportError as exc:
        raise ImportError(
            "The SFT sweep requires optuna and MLflow; install them with "
            "`pip install optuna mlflow`."
        ) from exc

    grid = generate_search_space()
    trial_limit = 2 if smoke else (len(grid) if max_trials is None else max_trials)
    if max_trials is not None:
        if isinstance(max_trials, bool) or max_trials <= 0:
            raise ValueError("max_trials must be a positive integer")
        trial_limit = min(trial_limit, max_trials)
    if smoke:
        trial_limit = min(trial_limit, 2)
        cfg.train.max_steps = 2
        cfg.train.train_examples_per_task = 2
        cfg.train.tiny_subset = True
    if trial_limit > len(grid):
        raise ValueError(f"max_trials cannot exceed the {len(grid)} grid combinations")

    cfg.eval.split = "val"
    score_weights = _score_weights(cfg)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(
            {
                "rank": list(RANKS),
                "learning_rate": list(LEARNING_RATES),
                "task_mix": list(TASK_MIXES),
            }
        ),
    )
    rows: list[dict[str, Any]] = []
    csv_path = Path(reports_dir) / "trials.csv"

    # The parent metadata run is closed before trials; each SFT tracking run is
    # tagged with this parent ID by the wrapper below.
    with start_run(cfg) as parent_run:
        parent_id = parent_run.info.run_id
        mlflow.set_tag("mlflow.runName", "sweep")

    sft_module = importlib.import_module("shoptune.train.sft")
    from shoptune.eval.run import _create_model, run_evaluation

    start_run_attribute = "start_run"
    original_start_run = getattr(sft_module, start_run_attribute)
    active_trial_run_id: list[str] = []

    @contextmanager
    def child_start_run(trial_cfg: DictConfig) -> Any:
        with original_start_run(trial_cfg) as run:
            active_trial_run_id.append(str(run.info.run_id))
            mlflow.set_tag("mlflow.parentRunId", parent_id)
            yield run

    def objective(trial: Any) -> float:
        params = {
            "rank": trial.suggest_categorical("rank", list(RANKS)),
            "learning_rate": trial.suggest_categorical("learning_rate", list(LEARNING_RATES)),
            "task_mix": trial.suggest_categorical("task_mix", list(TASK_MIXES)),
        }
        trial_cfg = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)))
        trial_cfg.train.seed = cfg.train.seed
        trial_cfg.train.lora.r = params["rank"]
        trial_cfg.train.lora.alpha = params["rank"] * 2
        trial_cfg.train.learning_rate = params["learning_rate"]
        selected_mix = DEFAULT_SCORE_WEIGHTS if params["task_mix"] == "equal" else WEIGHTED_TASK_MIX
        trial_cfg.train.task_mix_weights = dict(selected_mix)
        active_trial_run_id.clear()
        setattr(sft_module, start_run_attribute, child_start_run)
        try:
            adapter_path = run_sft(trial_cfg)
        finally:
            setattr(sft_module, start_run_attribute, original_start_run)
        if not active_trial_run_id:
            raise RuntimeError("SFT trial did not create an MLflow run")
        run_id = active_trial_run_id[-1]

        eval_cfg = cast(
            DictConfig,
            OmegaConf.create(OmegaConf.to_container(trial_cfg, resolve=True)),
        )
        eval_cfg.eval.split = "val"
        eval_cfg.model.backend = "sft"
        eval_cfg.model.adapter_path = str(adapter_path)
        evaluation_model = _create_model(eval_cfg)
        metrics = run_evaluation(
            eval_cfg,
            evaluation_model,
            split="val",
            reports_dir=Path(reports_dir) / "evaluations" / f"trial_{trial.number:02d}",
        )
        task_metrics = metrics.get("tasks")
        if not isinstance(task_metrics, Mapping):
            raise ValueError("Validation evaluation did not return task metrics")
        combined_score = score_task_metrics(task_metrics, score_weights)
        metric_values = {
            task: (
                float(task_metrics[task][MAIN_METRICS[task].split(".")[-1]])
                if "." not in MAIN_METRICS[task]
                else float(task_metrics[task]["classification_on_valid_predictions"]["macro_f1"])
            )
            for task in TASKS
        }
        mlflow.start_run(run_id=run_id)
        try:
            mlflow.log_metrics(
                {
                    "val/attribute_extraction_exact_match_rate": metric_values[TASKS[0]],
                    "val/search_relevance_macro_f1": metric_values[TASKS[1]],
                    "val/grounded_qa_faithfulness": metric_values[TASKS[2]],
                    "val/combined_score": combined_score,
                }
            )
            mlflow.set_tag("sweep_task_mix", str(params["task_mix"]))
        finally:
            mlflow.end_run()
        row = {
            "trial": trial.number,
            **params,
            "seed": trial_cfg.train.seed,
            "val_attribute_extraction_exact_match_rate": metric_values[TASKS[0]],
            "val_search_relevance_macro_f1": metric_values[TASKS[1]],
            "val_grounded_qa_faithfulness": metric_values[TASKS[2]],
            "combined_score": combined_score,
            "mlflow_run_id": run_id,
        }
        rows.append(row)
        _write_trial_rows(rows, csv_path)
        return combined_score

    try:
        study.optimize(objective, n_trials=trial_limit)
    finally:
        _write_trial_rows(rows, csv_path)
    mlflow.start_run(run_id=parent_id)
    try:
        mlflow.log_artifact(str(csv_path), artifact_path="sweep")
    finally:
        mlflow.end_run()
    return rows


def _parse_args(argv: Sequence[str] | None = None) -> tuple[int | None, bool, list[str]]:
    parser = argparse.ArgumentParser(description="Run the ShopTune validation hyperparameter grid.")
    parser.add_argument("--max-trials", type=int, help="Run at most this many grid combinations.")
    parser.add_argument("--smoke", action="store_true", help="Run two tiny training trials.")
    args, overrides = parser.parse_known_args(argv)
    if args.max_trials is not None and args.max_trials <= 0:
        parser.error("--max-trials must be positive")
    return args.max_trials, args.smoke, overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Parse command-line options and launch the sweep."""
    max_trials, smoke, overrides = _parse_args(argv)
    config = load_config(overrides)
    rows = run_sweep(config, max_trials=max_trials, smoke=smoke)
    print(f"Wrote {len(rows)} validation trials to {CSV_PATH}")


if __name__ == "__main__":
    main()

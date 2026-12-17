"""Measure general MMLU performance for the base, SFT, and DPO policies."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from shoptune.eval.compare import _latest_run
from shoptune.utils.config import load_config

MMLU_TASKS = (
    "mmlu_abstract_algebra",
    "mmlu_anatomy",
    "mmlu_college_biology",
    "mmlu_high_school_us_history",
    "mmlu_professional_law",
)


def _adapter_details(metrics: Mapping[str, Any]) -> tuple[str, str]:
    """Return an evaluated adapter path and its base model name."""
    config = metrics.get("config")
    model_config = config.get("model") if isinstance(config, Mapping) else None
    adapter_path_value = (
        model_config.get("adapter_path") if isinstance(model_config, Mapping) else None
    )
    if not isinstance(adapter_path_value, str) or not adapter_path_value.strip():
        raise ValueError("Saved adapter evaluation does not contain config.model.adapter_path")
    adapter_path = Path(adapter_path_value).expanduser()
    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_path.is_dir() or not adapter_config_path.is_file():
        raise FileNotFoundError(f"PEFT adapter or adapter_config.json not found: {adapter_path}")
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError(f"Adapter config has no base_model_name_or_path: {adapter_config_path}")
    return str(adapter_path.resolve()), base_model.strip()


def _metric_value(task_metrics: Mapping[str, Any]) -> float:
    """Extract MMLU accuracy from a harness task result."""
    candidates = [
        (key, value)
        for key, value in task_metrics.items()
        if isinstance(key, str) and key.split(",", maxsplit=1)[0] == "acc"
    ]
    if not candidates:
        raise ValueError("Harness MMLU result does not contain an accuracy metric")
    for _, value in candidates:
        if isinstance(value, int | float) and not isinstance(value, bool):
            numeric_value = float(value)
            if math.isfinite(numeric_value):
                return numeric_value
    raise ValueError("Harness MMLU accuracy is not a finite number")


def _sample_count(
    sample_results: Mapping[str, Any] | None,
    task_name: str,
    default_count: int,
) -> int:
    if sample_results is None:
        return default_count
    task_samples = sample_results.get(task_name)
    if isinstance(task_samples, Mapping):
        for key in ("effective", "original"):
            count = task_samples.get(key)
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                return count
    return default_count


def _summarize_harness_result(
    result: Any,
    *,
    tasks: Sequence[str],
    per_task_limit: int,
) -> dict[str, Any]:
    """Summarize task accuracy and a prompt-count-weighted overall score."""
    if not isinstance(result, Mapping):
        raise ValueError("lm-evaluation-harness returned no result mapping")
    results = result.get("results")
    if not isinstance(results, Mapping):
        raise ValueError("lm-evaluation-harness result has no results mapping")
    sample_results_value = result.get("n-samples")
    sample_results = sample_results_value if isinstance(sample_results_value, Mapping) else None
    task_summaries: dict[str, dict[str, float | int]] = {}
    total_samples = 0
    weighted_accuracy = 0.0
    for task_name in tasks:
        task_metrics = results.get(task_name)
        if not isinstance(task_metrics, Mapping):
            raise ValueError(f"lm-evaluation-harness returned no result for {task_name}")
        accuracy = _metric_value(task_metrics)
        count = _sample_count(sample_results, task_name, per_task_limit)
        task_summaries[task_name] = {"accuracy": accuracy, "prompts": count}
        total_samples += count
        weighted_accuracy += accuracy * count
    if not total_samples:
        raise ValueError("lm-evaluation-harness evaluated zero prompts")
    return {
        "accuracy": weighted_accuracy / total_samples,
        "prompts": total_samples,
        "tasks": task_summaries,
    }


def run_forgetting_benchmark(
    config: Any,
    *,
    runs_dir: str | Path = "reports/runs",
    output_path: str | Path = "reports/forgetting.md",
) -> Path:
    """Evaluate base, SFT, and DPO on a small, seeded MMLU sample."""
    mode_name = str(config.mode.name)
    if mode_name not in {"smoke", "full"}:
        raise ValueError("mode.name must be 'smoke' or 'full'")
    total_prompts = 20 if mode_name == "smoke" else 200
    per_task_limit = total_prompts // len(MMLU_TASKS)
    seed = int(config.train.seed)

    sft_metrics, _ = _latest_run("sft", Path(runs_dir))
    dpo_metrics, _ = _latest_run("dpo", Path(runs_dir))
    sft_adapter, sft_base = _adapter_details(sft_metrics)
    dpo_adapter, dpo_base = _adapter_details(dpo_metrics)
    if sft_base != dpo_base:
        raise ValueError(
            f"SFT and DPO adapters use different base models: {sft_base!r} vs {dpo_base!r}"
        )

    try:
        lm_eval = importlib.import_module("lm_eval")
        import torch
    except ImportError as exc:
        raise ImportError(
            'Forgetting evaluation requires `python -m pip install -e ".[bench]"`.'
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trust_remote_code = bool(config.model.trust_remote_code)
    model_args: dict[str, dict[str, str | bool]] = {
        "Base": {"pretrained": sft_base, "trust_remote_code": trust_remote_code},
        "SFT": {
            "pretrained": sft_base,
            "peft": sft_adapter,
            "trust_remote_code": trust_remote_code,
        },
        "DPO": {
            "pretrained": dpo_base,
            "peft": dpo_adapter,
            "trust_remote_code": trust_remote_code,
        },
    }

    def simple_evaluate(model_kwargs: Mapping[str, str | bool]) -> Any:
        return lm_eval.simple_evaluate(
            model="hf",
            model_args=dict(model_kwargs),
            tasks=list(MMLU_TASKS),
            num_fewshot=0,
            batch_size=1,
            device=device,
            limit=per_task_limit,
            log_samples=False,
            random_seed=seed,
            numpy_random_seed=seed,
            torch_random_seed=seed,
            fewshot_random_seed=seed,
        )

    summaries: dict[str, dict[str, Any]] = {}
    for label, arguments in model_args.items():
        result = simple_evaluate(arguments)
        summaries[label] = _summarize_harness_result(
            result,
            tasks=MMLU_TASKS,
            per_task_limit=per_task_limit,
        )
        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    base_score = float(summaries["Base"]["accuracy"])

    def percent(value: float) -> str:
        return f"{value * 100:.2f}%"

    lines = [
        "# General capability / forgetting check",
        "",
        f"Mode: **{mode_name}**. Benchmark: lm-evaluation-harness MMLU slice, "
        f"{total_prompts} prompt limit across {len(MMLU_TASKS)} subjects "
        f"({per_task_limit} per subject), zero-shot, seed {seed}.",
        "",
        "| Model | MMLU accuracy | Delta vs base | Prompts evaluated |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label in ("Base", "SFT", "DPO"):
        summary = summaries[label]
        delta = float(summary["accuracy"]) - base_score
        lines.append(
            f"| {label} | {percent(float(summary['accuracy']))} | "
            f"{delta * 100:+.2f} points | {summary['prompts']} |"
        )
    lines.extend(
        [
            "",
            "## Per-subject accuracy",
            "",
            "| MMLU subject | Base | SFT | DPO | SFT delta vs base | DPO delta vs base |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for task_name in MMLU_TASKS:
        scores = {
            label: float(summary["tasks"][task_name]["accuracy"])
            for label, summary in summaries.items()
        }
        lines.append(
            f"| {task_name.removeprefix('mmlu_').replace('_', ' ')} | "
            f"{percent(scores['Base'])} | {percent(scores['SFT'])} | {percent(scores['DPO'])} | "
            f"{(scores['SFT'] - scores['Base']) * 100:+.2f} points | "
            f"{(scores['DPO'] - scores['Base']) * 100:+.2f} points |"
        )
    lines.extend(
        [
            "",
            "This small MMLU slice is a forgetting diagnostic, not a substitute for a full "
            "benchmark or a precise estimate of general capability.",
            "",
        ]
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check general-task forgetting after SFT and DPO.")
    parser.add_argument("--mode", choices=("smoke", "full"), default=None)
    parser.add_argument("--runs-dir", default="reports/runs")
    parser.add_argument("--output", default="reports/forgetting.md")
    args = parser.parse_args(argv)
    overrides = [f"mode={args.mode}"] if args.mode else []
    config = load_config(overrides)
    report = run_forgetting_benchmark(config, runs_dir=args.runs_dir, output_path=args.output)
    print(f"Wrote forgetting report: {report}")


if __name__ == "__main__":
    main()

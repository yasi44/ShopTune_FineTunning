"""Compare saved evaluation runs and render task-level score charts."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

MetricFormat = Literal["percent", "seconds", "tokens", "cost"]


@dataclass(frozen=True)
class MetricSpec:
    """Describe a headline metric and where it is stored in a run report."""

    label: str
    task: str
    path: tuple[str, ...]
    format: MetricFormat
    chart_label: str


@dataclass(frozen=True)
class MetricReading:
    """Hold one numeric metric, its optional confidence interval, or its absence."""

    value: float | None
    interval: tuple[float, float] | None
    missing_reason: str | None


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "A JSON validity",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "json_validity_rate"),
        "percent",
        "JSON valid",
    ),
    MetricSpec(
        "A schema validity",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "schema_validity_rate"),
        "percent",
        "Schema valid",
    ),
    MetricSpec(
        "A exact match",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "exact_match_rate"),
        "percent",
        "Exact match",
    ),
    MetricSpec(
        "A hallucinated values",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "hallucinated_value_rate"),
        "percent",
        "Hallucinated",
    ),
    MetricSpec(
        "A brand F1",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "per_attribute", "brand", "f1"),
        "percent",
        "Brand F1",
    ),
    MetricSpec(
        "A category F1",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "per_attribute", "category", "f1"),
        "percent",
        "Category F1",
    ),
    MetricSpec(
        "A color F1",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "per_attribute", "color", "f1"),
        "percent",
        "Color F1",
    ),
    MetricSpec(
        "A material F1",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "per_attribute", "material", "f1"),
        "percent",
        "Material F1",
    ),
    MetricSpec(
        "A size F1",
        "attribute_extraction",
        ("tasks", "attribute_extraction", "per_attribute", "size", "f1"),
        "percent",
        "Size F1",
    ),
    MetricSpec(
        "B schema validity",
        "search_relevance",
        ("tasks", "search_relevance", "schema_validity_rate"),
        "percent",
        "Schema valid",
    ),
    MetricSpec(
        "B accuracy (incl. invalid)",
        "search_relevance",
        ("tasks", "search_relevance", "overall_accuracy_including_invalid"),
        "percent",
        "Accuracy incl. invalid",
    ),
    MetricSpec(
        "B accuracy (valid only)",
        "search_relevance",
        ("tasks", "search_relevance", "classification_on_valid_predictions", "accuracy"),
        "percent",
        "Accuracy valid",
    ),
    MetricSpec(
        "B macro-F1 (valid only)",
        "search_relevance",
        ("tasks", "search_relevance", "classification_on_valid_predictions", "macro_f1"),
        "percent",
        "Macro-F1",
    ),
    MetricSpec(
        "B NDCG@10",
        "search_relevance",
        ("tasks", "search_relevance", "classification_on_valid_predictions", "ndcg_at_10"),
        "percent",
        "NDCG@10",
    ),
    MetricSpec(
        "C faithfulness",
        "grounded_qa",
        ("tasks", "grounded_qa", "faithfulness"),
        "percent",
        "Faithfulness",
    ),
    MetricSpec(
        "C correct refusal",
        "grounded_qa",
        ("tasks", "grounded_qa", "correct_refusal_rate"),
        "percent",
        "Correct refusal",
    ),
    MetricSpec(
        "C false refusal",
        "grounded_qa",
        ("tasks", "grounded_qa", "false_refusal_rate"),
        "percent",
        "False refusal",
    ),
    MetricSpec(
        "C LLM judge score",
        "grounded_qa",
        ("tasks", "grounded_qa", "llm_judge_mean_score"),
        "percent",
        "LLM judge",
    ),
    MetricSpec(
        "System p50 latency",
        "system",
        ("system", "latency_p50_seconds"),
        "seconds",
        "p50 latency",
    ),
    MetricSpec(
        "System p95 latency",
        "system",
        ("system", "latency_p95_seconds"),
        "seconds",
        "p95 latency",
    ),
    MetricSpec(
        "System mean tokens/sec",
        "system",
        ("system", "mean_tokens_per_second"),
        "tokens",
        "Tokens/sec",
    ),
    MetricSpec(
        "System cost per 1k requests",
        "system",
        ("system", "estimated_cost_per_1k_requests"),
        "cost",
        "Cost / 1k",
    ),
)
TASKS: tuple[str, ...] = ("attribute_extraction", "search_relevance", "grounded_qa")
TASK_TITLES = {
    "attribute_extraction": "Task A - Attribute extraction",
    "search_relevance": "Task B - Search relevance",
    "grounded_qa": "Task C - Grounded QA",
}


def _validate_run(path: Path, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Metrics file must contain a JSON object: {path}")
    if not isinstance(value.get("model"), str) or not value["model"]:
        raise ValueError(f"Metrics file must include a non-empty model name: {path}")
    if not isinstance(value.get("split"), str) or not value["split"]:
        raise ValueError(f"Metrics file must include a non-empty split name: {path}")
    if not isinstance(value.get("tasks"), dict) or not isinstance(value.get("system"), dict):
        raise ValueError(f"Metrics file must include tasks and system objects: {path}")
    return value


def load_runs(runs_dir: str | Path = "reports/runs") -> list[dict[str, Any]]:
    """Read and validate every model's saved metrics JSON."""
    directory = Path(runs_dir)
    paths = sorted(directory.glob("*/metrics.json"))
    if not paths:
        raise FileNotFoundError(f"No metrics files found under {directory}")
    runs = [_validate_run(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    return sorted(runs, key=lambda run: (run["model"].casefold(), run["split"].casefold()))


def _value_at_path(run: dict[str, Any], path: Sequence[str]) -> Any:
    value: Any = run
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _missing_reason(run: dict[str, Any], metric: MetricSpec) -> str:
    tasks = run["tasks"]
    config = run.get("config")
    eval_config = config.get("eval", {}) if isinstance(config, dict) else {}
    if metric.task in TASKS and metric.task not in tasks:
        return "no labeled rows for this task; the evaluation runner skips unlabeled tasks"
    if metric.task == "grounded_qa":
        if metric.path[-1] == "faithfulness" and not (
            isinstance(eval_config, dict) and eval_config.get("nli_enabled") is True
        ):
            return "NLI scoring is disabled in this run's evaluation config"
        if metric.path[-1] == "llm_judge_mean_score":
            judge_name = (
                eval_config.get("judge_model_name") if isinstance(eval_config, dict) else None
            )
            if not judge_name:
                return "no LLM judge model is configured for this run"
        if metric.path[-1] in {"correct_refusal_rate", "false_refusal_rate"}:
            return "the split has no examples in the required answerable/refusal group"
    if metric.path[-1] == "estimated_cost_per_1k_requests":
        input_price = None
        output_price = None
        if isinstance(eval_config, dict):
            input_price = eval_config.get("input_price_per_1k_tokens")
            output_price = eval_config.get("output_price_per_1k_tokens")
        if input_price is None or output_price is None:
            return "input and output token prices are not configured"
        return "cost could not be calculated from this run's usage data"
    if "classification_on_valid_predictions" in metric.path:
        return "no schema-valid Task B predictions were available"
    return "this metric was not recorded in the saved metrics file"


def _read_metric(run: dict[str, Any], metric: MetricSpec) -> MetricReading:
    raw = _value_at_path(run, metric.path)
    if isinstance(raw, dict):
        value = _numeric_value(raw.get("value"))
        raw_interval = raw.get("ci_95")
    else:
        value = _numeric_value(raw)
        raw_interval = None

    if value is None:
        return MetricReading(None, None, _missing_reason(run, metric))

    interval: tuple[float, float] | None = None
    if (
        isinstance(raw_interval, list)
        and len(raw_interval) == 2
        and (lower := _numeric_value(raw_interval[0])) is not None
        and (upper := _numeric_value(raw_interval[1])) is not None
        and lower <= upper
    ):
        interval = (lower, upper)
    return MetricReading(value, interval, None)


def _format_metric(reading: MetricReading, metric: MetricSpec) -> str:
    if reading.value is None:
        return "n/a"
    value = reading.value
    interval = reading.interval
    if metric.format == "percent":
        result = f"{value * 100:.1f}%"
        if interval is not None:
            result += f" (95% CI: {interval[0] * 100:.1f}-{interval[1] * 100:.1f}%)"
        return result
    if metric.format == "seconds":
        result = f"{value:.2f} s"
        if interval is not None:
            result += f" (95% CI: {interval[0]:.2f}-{interval[1]:.2f} s)"
        return result
    if metric.format == "tokens":
        result = f"{value:.2f}"
        if interval is not None:
            result += f" (95% CI: {interval[0]:.2f}-{interval[1]:.2f})"
        return result
    result = f"${value:.4f}"
    if interval is not None:
        result += f" (95% CI: ${interval[0]:.4f}-${interval[1]:.4f})"
    return result


def _markdown_table(runs: Sequence[dict[str, Any]]) -> str:
    headings = ["Model", "Split", *(metric.label for metric in METRICS)]
    lines = [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    for run in runs:
        model_name = run["model"].replace("|", "\\|")
        cells = [model_name, run["split"]]
        cells.extend(_format_metric(_read_metric(run, metric), metric) for metric in METRICS)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _notes(runs: Sequence[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for run in runs:
        for metric in METRICS:
            reading = _read_metric(run, metric)
            identity = (run["model"], run["split"])
            if reading.value is None and reading.missing_reason is not None:
                key = (*identity, metric.label)
                if key not in seen:
                    notes.append(
                        f"- {run['model']} ({run['split']}), {metric.label}: "
                        f"{reading.missing_reason}."
                    )
                    seen.add(key)
            elif reading.value is not None and reading.interval is None:
                key = (*identity, metric.label)
                if key not in seen:
                    notes.append(
                        f"- {run['model']} ({run['split']}), {metric.label}: "
                        "the point estimate is available, but no 95% CI was saved."
                    )
                    seen.add(key)
    if not notes:
        notes.append("- All displayed metrics were computed and have saved confidence intervals.")
    notes.append(
        "- Detailed Task A per-attribute precision/recall, including extra fields, remain "
        "in each run's metrics.json."
    )
    notes.append(
        "- Lower hallucination and false-refusal rates are better; "
        "other scores are higher-is-better."
    )
    return notes


def _save_task_chart(
    runs: Sequence[dict[str, Any]],
    task: str,
    output_path: Path,
) -> None:
    metrics = [metric for metric in METRICS if metric.task == task and metric.format == "percent"]
    figure = Figure(figsize=(max(8, len(metrics) * 2.2), 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    has_scores = any(
        _read_metric(run, metric).value is not None for metric in metrics for run in runs
    )
    if not has_scores:
        axis.text(
            0.5,
            0.5,
            "No metrics available for this task",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_axis_off()
    else:
        model_count = len(runs)
        metric_count = len(metrics)
        group_width = 0.8
        bar_width = group_width / max(model_count, 1)
        model_positions = {(run["model"], run["split"]): index for index, run in enumerate(runs)}
        legend_metric = next(
            (
                index
                for index, metric in enumerate(metrics)
                if any(_read_metric(run, metric).value is not None for run in runs)
            ),
            None,
        )
        for metric_index, metric in enumerate(metrics):
            metric_readings = [
                (run, _read_metric(run, metric))
                for run in runs
                if _read_metric(run, metric).value is not None
            ]
            for run, reading in metric_readings:
                model_index = model_positions[(run["model"], run["split"])]
                center = metric_index + (model_index - (model_count - 1) / 2) * bar_width
                value = reading.value
                if value is None:
                    continue
                error = None
                if reading.interval is not None:
                    error = [
                        [max(0.0, value - reading.interval[0])],
                        [max(0.0, reading.interval[1] - value)],
                    ]
                axis.bar(
                    center,
                    value,
                    width=bar_width * 0.9,
                    label=(
                        f"{run['model']} ({run['split']})"
                        if metric_index == legend_metric
                        else None
                    ),
                    yerr=error,
                    capsize=3,
                )
        axis.set_xticks(range(metric_count))
        axis.set_xticklabels([metric.chart_label for metric in metrics], rotation=20, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.set_title(TASK_TITLES[task])
        axis.legend(loc="best")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)


def generate_report(
    runs_dir: str | Path = "reports/runs",
    output_path: str | Path = "reports/results.md",
    charts_dir: str | Path | None = None,
) -> Path:
    """Write the model comparison, missing-metric notes, and one chart per task."""
    runs = load_runs(runs_dir)
    report_path = Path(output_path)
    chart_directory = Path(charts_dir) if charts_dir is not None else report_path.parent / "charts"
    chart_names = {
        "attribute_extraction": "task_a_metrics.png",
        "search_relevance": "task_b_metrics.png",
        "grounded_qa": "task_c_metrics.png",
    }
    for task, filename in chart_names.items():
        _save_task_chart(runs, task, chart_directory / filename)

    relative_chart_directory = Path(chart_directory)
    if report_path.parent != Path("."):
        try:
            relative_chart_directory = relative_chart_directory.relative_to(report_path.parent)
        except ValueError:
            relative_chart_directory = Path(chart_directory)
    chart_sections = [
        f"### {TASK_TITLES[task]}\n\n"
        f"![{TASK_TITLES[task]}]({relative_chart_directory.as_posix()}/{filename})"
        for task, filename in chart_names.items()
    ]
    content = "\n".join(
        [
            "# Evaluation results",
            "",
            f"Comparison of {len(runs)} saved run(s). "
            "Cells include 95% confidence intervals when recorded.",
            "",
            "## Model comparison",
            "",
            _markdown_table(runs),
            "",
            "## Notes",
            "",
            *(_notes(runs)),
            "",
            "## Task charts",
            "",
            *chart_sections,
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")
    return report_path


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the comparison report from saved run metrics."""
    parser = argparse.ArgumentParser(description="Build the model evaluation comparison report.")
    parser.add_argument("--runs-dir", default="reports/runs")
    parser.add_argument("--output", default="reports/results.md")
    parser.add_argument("--charts-dir", default=None)
    arguments = parser.parse_args(argv)
    path = generate_report(arguments.runs_dir, arguments.output, arguments.charts_dir)
    print(f"Wrote evaluation report: {path}")


if __name__ == "__main__":
    main()

"""Summarize SFT grid trials with validation metrics and bootstrap uncertainty."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

TASK_COLUMNS = {
    "attribute_extraction": (
        "val_attribute_extraction_exact_match_rate",
        "exact_match_rate",
    ),
    "search_relevance": ("val_search_relevance_macro_f1", "macro_f1"),
    "grounded_qa": ("val_grounded_qa_faithfulness", "faithfulness"),
}


def _number(row: Mapping[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Trial row is missing a numeric {field!r} value") from exc
    if not math.isfinite(value):
        raise ValueError(f"Trial field {field!r} must be finite")
    return value


def _read_trials(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Sweep trials CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"trial", "rank", "learning_rate", "task_mix", "combined_score"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Trials CSV is missing columns: {', '.join(sorted(missing))}")
        rows: list[dict[str, Any]] = []
        for raw in reader:
            rows.append(
                {
                    "trial": int(raw["trial"]),
                    "rank": int(raw["rank"]),
                    "learning_rate": _number(raw, "learning_rate"),
                    "task_mix": raw["task_mix"],
                    "combined_score": _number(raw, "combined_score"),
                    "task_values": {
                        task: _number(raw, column) for task, (column, _) in TASK_COLUMNS.items()
                    },
                }
            )
    if not rows:
        raise ValueError(f"Sweep trials CSV is empty: {path}")
    return rows


def _nested_value(data: Mapping[str, Any], path: str) -> Any:
    value: Any = data
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"Evaluation metrics are missing {path!r}")
        value = value[part]
    return value


def _trial_score_interval(
    trial: Mapping[str, Any], evaluations_dir: Path
) -> tuple[float, float] | None:
    """Approximate a weighted score interval from task-level 95% bootstrap CIs."""
    metrics_path = evaluations_dir / f"trial_{int(trial['trial']):02d}" / "metrics.json"
    if not metrics_path.is_file():
        return None
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping):
        return None

    lows: list[float] = []
    highs: list[float] = []
    for task, (_, metric_path) in TASK_COLUMNS.items():
        task_value = tasks.get(task)
        if not isinstance(task_value, Mapping):
            return None
        if task == "search_relevance":
            metric_path = "classification_on_valid_predictions.macro_f1"
        metric = _nested_value(task_value, metric_path)
        interval = metric.get("ci_95") if isinstance(metric, Mapping) else None
        if (
            not isinstance(interval, Sequence)
            or isinstance(interval, str | bytes)
            or len(interval) != 2
        ):
            return None
        low, high = float(interval[0]), float(interval[1])
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            return None
        lows.append(low)
        highs.append(high)
    # Each task contributes equally by default in the sweep's score; these bounds
    # conservatively propagate the task intervals to the combined score.
    return sum(lows) / len(lows), sum(highs) / len(highs)


def _significance_label(left: Mapping[str, Any], right: Mapping[str, Any]) -> str:
    left_interval = left.get("score_ci")
    right_interval = right.get("score_ci")
    if left_interval is None or right_interval is None:
        return "significance unavailable (bootstrap CI missing)"
    if left_interval[0] <= right_interval[1] and right_interval[0] <= left_interval[1]:
        return "not significant (95% bootstrap intervals overlap)"
    return "intervals do not overlap"


def _plot_parameter(
    trials: Sequence[Mapping[str, Any]],
    *,
    field: str,
    label: str,
    output_path: Path,
) -> None:
    groups: dict[float, list[Mapping[str, Any]]] = {}
    for trial in trials:
        groups.setdefault(float(trial[field]), []).append(trial)
    x_values = sorted(groups)
    means = [
        sum(float(row["combined_score"]) for row in groups[x]) / len(groups[x]) for x in x_values
    ]
    figure = Figure(figsize=(7, 4.2), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for x_value in x_values:
        members = groups[x_value]
        axis.scatter(
            [x_value] * len(members),
            [float(row["combined_score"]) for row in members],
            alpha=0.55,
            color="#3178a8",
        )
    axis.plot(x_values, means, marker="o", color="#d06b2c", label="mean score")
    axis.set_xlabel(label)
    axis.set_ylabel("Combined validation score")
    axis.set_title(f"Validation score vs {label.lower()}")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.savefig(output_path, dpi=150)


def generate_report(
    trials_csv: str | Path = "reports/sweep/trials.csv",
    output_path: str | Path = "reports/sweep/summary.md",
    *,
    evaluations_dir: str | Path | None = None,
) -> Path:
    """Write a ranked markdown report, two plots, and number-based takeaways."""
    csv_path = Path(trials_csv)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    trials = _read_trials(csv_path)
    eval_dir = Path(evaluations_dir) if evaluations_dir else csv_path.parent / "evaluations"
    for trial in trials:
        trial["score_ci"] = _trial_score_interval(trial, eval_dir)
    ranked = sorted(trials, key=lambda trial: trial["combined_score"], reverse=True)
    best = ranked[0]

    rank_plot = destination.parent / "score_vs_rank.png"
    lr_plot = destination.parent / "score_vs_learning_rate.png"
    _plot_parameter(trials, field="rank", label="LoRA rank", output_path=rank_plot)
    _plot_parameter(
        trials,
        field="learning_rate",
        label="Learning rate",
        output_path=lr_plot,
    )

    table_rows = [
        "| # | Trial | Rank | Learning rate | Task mix | Combined score | 95% score CI | vs best |",
        "|--:|--:|--:|--:|:--|--:|:--|:--|",
    ]
    for position, trial in enumerate(ranked, start=1):
        interval = trial["score_ci"]
        interval_text = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "unavailable"
        comparison = "best" if trial is best else _significance_label(best, trial)
        table_rows.append(
            f"| {position} | {trial['trial']} | {trial['rank']} | "
            f"{trial['learning_rate']:.1e} | {trial['task_mix']} | "
            f"{trial['combined_score']:.4f} | {interval_text} | {comparison} |"
        )

    task_display = {
        "attribute_extraction": "Attribute extraction exact match",
        "search_relevance": "Search relevance macro-F1",
        "grounded_qa": "Grounded QA faithfulness",
    }
    best_task_lines = []
    for task in TASK_COLUMNS:
        value = best["task_values"][task]
        best_task_lines.append(f"- {task_display[task]}: {value:.3f} ({value * 100:.1f}%)")

    rank_groups: dict[int, list[float]] = {}
    lr_groups: dict[float, list[float]] = {}
    mix_groups: dict[str, list[float]] = {}
    for trial in trials:
        rank_groups.setdefault(int(trial["rank"]), []).append(float(trial["combined_score"]))
        lr_groups.setdefault(float(trial["learning_rate"]), []).append(
            float(trial["combined_score"])
        )
        mix_groups.setdefault(str(trial["task_mix"]), []).append(float(trial["combined_score"]))
    rank_means = {rank: sum(scores) / len(scores) for rank, scores in rank_groups.items()}
    lr_means = {lr: sum(scores) / len(scores) for lr, scores in lr_groups.items()}
    mix_means = {mix: sum(scores) / len(scores) for mix, scores in mix_groups.items()}

    takeaways = [
        f"- Rank {best['rank']} had the top single-trial score ({best['combined_score']:.3f}); "
        "higher rank increases adapter capacity and can increase overfitting risk.",
    ]
    if len(rank_means) >= 2:
        low_rank, high_rank = min(rank_means), max(rank_means)
        delta_points = (rank_means[high_rank] - rank_means[low_rank]) * 100
        size_ratio = high_rank / low_rank
        significance = _significance_label(
            _group_interval(rank_groups[high_rank], trials, "rank", high_rank),
            _group_interval(rank_groups[low_rank], trials, "rank", low_rank),
        )
        takeaways.append(
            f"- Rank {high_rank} averaged {delta_points:+.1f} points vs rank {low_rank} "
            f"at {size_ratio:.1f}x the adapter rank; {significance}."
        )
    if len(lr_means) >= 2:
        best_lr = max(lr_means, key=lambda value: lr_means[value])
        other_lr = min(lr_means, key=lambda value: lr_means[value])
        delta_points = (lr_means[best_lr] - lr_means[other_lr]) * 100
        takeaways.append(
            f"- Learning rate {best_lr:.1e} averaged {delta_points:+.1f} points vs "
            f"{other_lr:.1e}; {_group_significance(trials, 'learning_rate', best_lr, other_lr)}."
        )
    elif len(mix_means) >= 2:
        best_mix = max(mix_means, key=lambda value: mix_means[value])
        other_mix = min(mix_means, key=lambda value: mix_means[value])
        delta_points = (mix_means[best_mix] - mix_means[other_mix]) * 100
        takeaways.append(
            f"- The {best_mix} task mix averaged {delta_points:+.1f} points vs {other_mix}; "
            f"{_group_significance(trials, 'task_mix', best_mix, other_mix)}."
        )

    # Exactly three concise takeaways, filling the last slot from task mix when
    # available so all three searched dimensions are represented.
    if len(takeaways) < 3 and len(mix_means) >= 2:
        best_mix = max(mix_means, key=lambda value: mix_means[value])
        other_mix = min(mix_means, key=lambda value: mix_means[value])
        delta_points = (mix_means[best_mix] - mix_means[other_mix]) * 100
        takeaways.append(
            f"- The {best_mix} task mix averaged {delta_points:+.1f} points vs {other_mix}; "
            f"{_group_significance(trials, 'task_mix', best_mix, other_mix)}."
        )
    takeaways = takeaways[:3]

    relative_rank_plot = Path("score_vs_rank.png")
    relative_lr_plot = Path("score_vs_learning_rate.png")
    report = [
        "# SFT sweep summary",
        "",
        f"Ranked {len(ranked)} trials by combined validation score. Bootstrap intervals "
        "are propagated from the three per-task 95% intervals; overlapping intervals "
        "are flagged as not significant.",
        "",
        *table_rows,
        "",
        "## Score by LoRA rank",
        "",
        f"![Validation score versus LoRA rank]({relative_rank_plot.as_posix()})",
        "",
        "## Score by learning rate",
        "",
        f"![Validation score versus learning rate]({relative_lr_plot.as_posix()})",
        "",
        "## Best trial per-task metrics",
        "",
        f"Trial {best['trial']} (rank {best['rank']}, learning rate "
        f"{best['learning_rate']:.1e}, {best['task_mix']} mix):",
        *best_task_lines,
        "",
        "## Takeaways",
        "",
        *takeaways,
        "",
        "Intervals are approximate score intervals formed from separate task-level "
        "bootstrap intervals. A direct paired bootstrap over the combined score would "
        "give a more precise comparison.",
        "",
    ]
    destination.write_text("\n".join(report), encoding="utf-8")
    return destination


def _group_interval(
    scores: Sequence[float],
    trials: Sequence[Mapping[str, Any]],
    field: str,
    value: Any,
) -> dict[str, Any]:
    selected = [trial for trial in trials if trial[field] == value and trial.get("score_ci")]
    if not selected:
        return {"score_ci": None}
    lows = [trial["score_ci"][0] for trial in selected]
    highs = [trial["score_ci"][1] for trial in selected]
    return {"score_ci": (sum(lows) / len(lows), sum(highs) / len(highs))}


def _group_significance(
    trials: Sequence[Mapping[str, Any]], field: str, left: Any, right: Any
) -> str:
    return _significance_label(
        _group_interval([], trials, field, left),
        _group_interval([], trials, field, right),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the sweep report from the saved trials CSV."""
    parser = argparse.ArgumentParser(description="Build the ShopTune SFT sweep report.")
    parser.add_argument("--trials", default="reports/sweep/trials.csv")
    parser.add_argument("--output", default="reports/sweep/summary.md")
    args = parser.parse_args(argv)
    path = generate_report(args.trials, args.output)
    print(f"Wrote sweep summary: {path}")


if __name__ == "__main__":
    main()

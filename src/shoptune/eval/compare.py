"""Compare saved evaluation predictions using paired bootstrap intervals."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from shoptune.data.schemas import RelevanceLabel
from shoptune.eval.metrics_extraction import compute_extraction_metrics
from shoptune.eval.parsing import parse_relevance_label
from shoptune.eval.stats import bootstrap_ci
from shoptune.utils.config import load_config

REFUSAL_TEXT = "I don't have that information for this product."
REGRESSION_METRICS: dict[str, str] = {
    "A JSON validity": "higher",
    "A schema validity": "higher",
    "A exact match": "higher",
    "A hallucinated values": "lower",
    "B schema validity": "higher",
    "B accuracy (incl. invalid)": "higher",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _base_metrics(row: Mapping[str, Any], nli_scorer: Any | None = None) -> dict[str, float]:
    """Compute comparable single-example metrics from a saved prediction row."""
    task = row.get("task")
    raw_prediction = row.get("raw_prediction")
    gold_output = row.get("gold_output")
    if (
        not isinstance(task, str)
        or not isinstance(raw_prediction, str)
        or not isinstance(gold_output, str)
    ):
        raise ValueError("Each prediction row must define task, raw_prediction, and gold_output")
    values: dict[str, float] = {}
    if task == "attribute_extraction":
        score = compute_extraction_metrics(
            [raw_prediction],
            [gold_output],
            [str(row.get("input", ""))],
        )
        values.update(
            {
                "A JSON validity": score.json_validity_rate,
                "A schema validity": score.schema_validity_rate,
                "A exact match": score.exact_match_rate,
                "A hallucinated values": score.hallucinated_value_rate,
            }
        )
    elif task == "search_relevance":
        gold = RelevanceLabel.model_validate_json(gold_output)
        predicted, _ = parse_relevance_label(raw_prediction)
        valid = isinstance(predicted, RelevanceLabel)
        values["B schema validity"] = float(valid)
        predicted_label = predicted.label if isinstance(predicted, RelevanceLabel) else None
        values["B accuracy (incl. invalid)"] = float(predicted_label == gold.label)
    elif task == "grounded_qa":
        is_refusal = raw_prediction.strip() == REFUSAL_TEXT
        unanswerable = gold_output.strip() == REFUSAL_TEXT
        if not unanswerable:
            values["C false refusal"] = float(is_refusal)
        else:
            values["C correct refusal"] = float(is_refusal)
        if nli_scorer is not None and not is_refusal:
            input_fields = json.loads(str(row.get("input", "{}")))
            if not isinstance(input_fields, dict):
                raise ValueError("Grounded-QA prediction input must be a JSON object")
            facts = input_fields.get("product_facts", input_fields.get("facts"))
            if facts is None:
                raise ValueError("Grounded-QA prediction input has no product facts")
            fact_text = facts if isinstance(facts, str) else json.dumps(facts, ensure_ascii=False)
            scores = nli_scorer.score([fact_text], [raw_prediction])
            if len(scores) != 1:
                raise ValueError("NLI scorer must return one score for each answer")
            values["C faithfulness"] = float(scores[0])
    for metric, source in (
        ("System latency (seconds)", "latency_seconds"),
        ("System tokens/sec", "tokens_per_second_estimate"),
    ):
        numeric_value = _number(row.get(source))
        if numeric_value is not None:
            values[metric] = numeric_value
    return values


def _read_prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Prediction at {path}:{line_number} must be a JSON object")
            rows.append(row)
    return rows


def _unique_by_id(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        example_id = row.get("id")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError("Every prediction row must have a non-empty id")
        if example_id in result:
            raise ValueError(f"Duplicate prediction id: {example_id}")
        result[example_id] = row
    return result


def compare_prediction_rows(
    predictions_a: Sequence[Mapping[str, Any]],
    predictions_b: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
    nli_scorer: Any | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap paired B-minus-A metric differences over shared example IDs."""
    if isinstance(bootstrap_samples, bool) or bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be a positive integer")
    rows_a = _unique_by_id(predictions_a)
    rows_b = _unique_by_id(predictions_b)
    if set(rows_a) != set(rows_b):
        missing_a = sorted(set(rows_b) - set(rows_a))
        missing_b = sorted(set(rows_a) - set(rows_b))
        raise ValueError(
            "Paired comparison requires identical example IDs; "
            f"missing from A={missing_a[:5]}, missing from B={missing_b[:5]}"
        )

    differences: dict[str, list[float]] = {}
    for example_id in sorted(rows_a):
        row_a = rows_a[example_id]
        row_b = rows_b[example_id]
        if row_a.get("task") != row_b.get("task"):
            raise ValueError(f"Task mismatch for paired example {example_id!r}")
        metrics_a = _base_metrics(row_a, nli_scorer)
        metrics_b = _base_metrics(row_b, nli_scorer)
        for name in metrics_a.keys() & metrics_b.keys():
            differences.setdefault(name, []).append(metrics_b[name] - metrics_a[name])

    results: list[dict[str, Any]] = []
    for index, (name, values) in enumerate(sorted(differences.items())):
        if not values:
            continue
        delta, interval = bootstrap_ci(values, n=bootstrap_samples, seed=seed + index)
        results.append(
            {
                "metric": name,
                "paired_count": len(values),
                "delta_b_minus_a": delta,
                "ci_95": interval,
                "significant": not interval[0] <= 0.0 <= interval[1],
            }
        )
    return results


def regression_violations(
    results: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
) -> tuple[list[str], list[str]]:
    """Find Task A/B regressions beyond the configured absolute point limit."""
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("regression threshold must be a finite fraction between 0 and 1")
    by_metric = {str(result.get("metric")): result for result in results}
    missing = [name for name in REGRESSION_METRICS if name not in by_metric]
    violations: list[str] = []
    for name, direction in REGRESSION_METRICS.items():
        result = by_metric.get(name)
        if result is None:
            continue
        delta = _number(result.get("delta_b_minus_a"))
        if delta is None:
            missing.append(name)
            continue
        regressed = delta > threshold if direction == "lower" else delta < -threshold
        if regressed:
            violations.append(
                f"{name}: DPO changed by {delta * 100:+.2f} points versus SFT "
                f"(allowed drop is {threshold * 100:.2f} points)"
            )
    return violations, missing


def _latest_run(alias: str, runs_dir: Path) -> tuple[dict[str, Any], Path]:
    if alias not in {"sft", "dpo"}:
        raise ValueError("Model aliases must be 'sft' or 'dpo'")
    matches: list[tuple[float, dict[str, Any], Path]] = []
    for metrics_path in runs_dir.glob("*/metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = metrics.get("config")
        model_config = config.get("model") if isinstance(config, dict) else None
        backend = model_config.get("backend") if isinstance(model_config, dict) else None
        if backend != alias or metrics.get("split") != "test":
            continue
        predictions_value = metrics.get("predictions_path")
        predictions_path = (
            Path(predictions_value)
            if isinstance(predictions_value, str)
            else metrics_path.parent / "predictions.jsonl"
        )
        if not predictions_path.is_file():
            continue
        matches.append((metrics_path.stat().st_mtime, metrics, predictions_path))
    if not matches:
        raise FileNotFoundError(f"No saved test evaluation for model={alias} under {runs_dir}")
    _, metrics, predictions_path = max(matches, key=lambda match: match[0])
    return metrics, predictions_path


def _display_delta(result: Mapping[str, Any]) -> str:
    delta = float(result["delta_b_minus_a"])
    lower, upper = result["ci_95"]
    metric_name = str(result["metric"])
    multiplier = 100 if metric_name.startswith(("A ", "B ", "C ")) else 1
    suffix = " pp" if multiplier == 100 else (" s" if "seconds" in metric_name else "")
    status = "" if result["significant"] else " — not significant"
    return (
        f"{metric_name}: {delta * multiplier:+.3f}{suffix} "
        f"(95% CI {lower * multiplier:+.3f} to {upper * multiplier:+.3f}{suffix}){status}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap comparison of saved model runs.")
    parser.add_argument("--a", default="sft", choices=("sft", "dpo"))
    parser.add_argument("--b", default="dpo", choices=("sft", "dpo"))
    parser.add_argument("--runs-dir", default="reports/runs")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--regression-check",
        action="store_true",
        help="Fail if DPO regresses beyond eval.regression_threshold on a Task A/B main metric.",
    )
    args = parser.parse_args(argv)

    metrics_a, path_a = _latest_run(args.a, Path(args.runs_dir))
    metrics_b, path_b = _latest_run(args.b, Path(args.runs_dir))
    if metrics_a.get("split") != metrics_b.get("split"):
        raise ValueError("Compared model runs must use the same evaluation split")
    predictions_a = _read_prediction_rows(path_a)
    predictions_b = _read_prediction_rows(path_b)
    nli_scorer = None
    config_a = metrics_a.get("config")
    config_b = metrics_b.get("config")
    eval_a = config_a.get("eval") if isinstance(config_a, dict) else None
    eval_b = config_b.get("eval") if isinstance(config_b, dict) else None
    if (
        isinstance(eval_a, dict)
        and isinstance(eval_b, dict)
        and eval_a.get("nli_enabled") is True
        and eval_b.get("nli_enabled") is True
    ):
        from shoptune.eval.metrics_qa import NLIEntailmentScorer

        nli_scorer = NLIEntailmentScorer()
    results = compare_prediction_rows(
        predictions_a,
        predictions_b,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        nli_scorer=nli_scorer,
    )
    print(f"Paired comparison: {args.b} minus {args.a} (split={metrics_a['split']})")
    for result in results:
        print(_display_delta(result))
    if not results:
        print("No common per-example metrics were available.")
    if args.regression_check:
        regression_threshold = float(load_config().eval.regression_threshold)
        violations, missing = regression_violations(results, threshold=regression_threshold)
        if missing:
            print(
                "REGRESSION CHECK FAILED: could not assess required main metric(s): "
                + ", ".join(missing)
            )
            raise SystemExit(1)
        if violations:
            print("REGRESSION CHECK FAILED:")
            for violation in violations:
                print(f"- {violation}")
            raise SystemExit(1)
        print(
            "REGRESSION CHECK PASSED: no Task A/B main metric regressed by more than "
            f"{regression_threshold * 100:.2f} points."
        )


if __name__ == "__main__":
    main()

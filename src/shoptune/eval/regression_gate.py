"""Block model promotions that regress evaluation quality or p95 latency."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from shoptune.train.registry import MODEL_NAME, _configure_mlflow
from shoptune.utils.config import load_config

app = typer.Typer(no_args_is_help=True, help="Evaluate or promote a candidate model version.")
PRODUCTION_TAG = "stage"
PRODUCTION_VALUE = "production"


@dataclass(frozen=True)
class GateRow:
    """Represent one quality or latency gate comparison for the console table."""

    name: str
    production: float | None
    candidate: float | None
    change: float | None
    limit: float
    status: str
    detail: str


@dataclass(frozen=True)
class GateResult:
    """Hold all comparison rows and whether a candidate can be promoted."""

    passed: bool
    rows: tuple[GateRow, ...]


# Higher-is-better metrics are compared as absolute percentage points. False
# refusal and hallucination rates are lower-is-better and invert the change.
QUALITY_METRICS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("Task A exact match", ("tasks", "attribute_extraction", "exact_match_rate"), True),
    (
        "Task A hallucinated values",
        ("tasks", "attribute_extraction", "hallucinated_value_rate"),
        False,
    ),
    (
        "Task B accuracy",
        ("tasks", "search_relevance", "overall_accuracy_including_invalid"),
        True,
    ),
    (
        "Task B macro-F1",
        ("tasks", "search_relevance", "classification_on_valid_predictions", "macro_f1"),
        True,
    ),
    ("Task C faithfulness", ("tasks", "grounded_qa", "faithfulness"), True),
    ("Task C correct refusal", ("tasks", "grounded_qa", "correct_refusal_rate"), True),
    ("Task C false refusal", ("tasks", "grounded_qa", "false_refusal_rate"), False),
)
LATENCY_PATH = ("system", "latency_p95_seconds")


def _resolve_metrics_path(path: str | Path) -> Path:
    """Accept a metrics.json path or a directory containing metrics.json."""
    selected = Path(path).expanduser()
    if selected.is_dir():
        selected /= "metrics.json"
    if not selected.is_file():
        raise FileNotFoundError(f"Metrics file does not exist: {selected}")
    return selected


def load_metrics(path: str | Path) -> dict[str, Any]:
    """Load a JSON metrics object, validating the sections used by the gate."""
    metrics_path = _resolve_metrics_path(path)
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid metrics JSON in {metrics_path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Metrics file must contain a JSON object: {metrics_path}")
    for section in ("tasks", "system"):
        if not isinstance(payload.get(section), dict):
            raise ValueError(f"Metrics file must contain a '{section}' object: {metrics_path}")
    return payload


def _value_at_path(metrics: dict[str, Any], path: Iterable[str]) -> float | None:
    value: Any = metrics
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def evaluate_gate(
    production: dict[str, Any],
    candidate: dict[str, Any],
    *,
    quality_drop_threshold: float = 0.02,
    latency_increase_threshold: float = 0.20,
) -> GateResult:
    """Compare quality scores and p95 latency, failing closed on incomplete comparisons."""
    if quality_drop_threshold < 0 or latency_increase_threshold < 0:
        raise ValueError("Regression thresholds cannot be negative")
    rows: list[GateRow] = []
    comparable_quality_metrics = 0
    for name, path, higher_is_better in QUALITY_METRICS:
        baseline_value = _value_at_path(production, path)
        candidate_value = _value_at_path(candidate, path)
        if baseline_value is None and candidate_value is None:
            rows.append(
                GateRow(name, None, None, None, quality_drop_threshold, "SKIP", "missing in both")
            )
            continue
        if baseline_value is None or candidate_value is None:
            side = "production" if baseline_value is None else "candidate"
            rows.append(
                GateRow(
                    name,
                    baseline_value,
                    candidate_value,
                    None,
                    quality_drop_threshold,
                    "FAIL",
                    f"missing from {side}",
                )
            )
            continue
        regression = (
            baseline_value - candidate_value
            if higher_is_better
            else candidate_value - baseline_value
        )
        comparable_quality_metrics += 1
        failed = regression > quality_drop_threshold
        direction = (
            ("drop" if regression >= 0 else "improvement")
            if higher_is_better
            else ("increase" if regression >= 0 else "decrease")
        )
        rows.append(
            GateRow(
                name,
                baseline_value,
                candidate_value,
                regression,
                quality_drop_threshold,
                "FAIL" if failed else "PASS",
                f"{direction} {abs(regression) * 100:.2f} pp",
            )
        )

    if comparable_quality_metrics == 0:
        rows.append(
            GateRow(
                "Quality metrics availability",
                None,
                None,
                None,
                quality_drop_threshold,
                "FAIL",
                "no comparable quality metrics",
            )
        )

    baseline_latency = _value_at_path(production, LATENCY_PATH)
    candidate_latency = _value_at_path(candidate, LATENCY_PATH)
    if baseline_latency is None or candidate_latency is None:
        side = (
            "both"
            if baseline_latency is None and candidate_latency is None
            else ("production" if baseline_latency is None else "candidate")
        )
        rows.append(
            GateRow(
                "System p95 latency",
                baseline_latency,
                candidate_latency,
                None,
                latency_increase_threshold,
                "FAIL",
                f"missing from {side}",
            )
        )
    else:
        increase = (
            candidate_latency / baseline_latency - 1
            if baseline_latency > 0
            else (0.0 if candidate_latency == 0 else math.inf)
        )
        failed = increase > latency_increase_threshold
        rows.append(
            GateRow(
                "System p95 latency",
                baseline_latency,
                candidate_latency,
                increase,
                latency_increase_threshold,
                "FAIL" if failed else "PASS",
                f"increase {increase * 100:.2f}%",
            )
        )
    return GateResult(passed=all(row.status != "FAIL" for row in rows), rows=tuple(rows))


def format_gate_table(result: GateResult) -> str:
    """Render a readable Markdown comparison table for pass and fail outcomes."""
    lines = [
        "| Metric | Production | Candidate | Regression | Limit | Result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in result.rows:
        production = "n/a" if row.production is None else f"{row.production:.4f}"
        candidate = "n/a" if row.candidate is None else f"{row.candidate:.4f}"
        if row.change is None:
            change = row.detail
        elif row.name == "System p95 latency":
            change = f"{row.change * 100:.2f}%"
        else:
            change = f"{row.change * 100:.2f} pp"
        limit = f"{row.limit * 100:.2f}%"
        lines.append(
            f"| {row.name} | {production} | {candidate} | {change} | {limit} | {row.status} |"
        )
    lines.append(f"\n**Gate: {'PASS' if result.passed else 'FAIL'}**")
    return "\n".join(lines)


def _production_version(client: Any, model_name: str) -> Any | None:
    versions = client.search_model_versions(f"name='{model_name}'")
    marked = [
        version for version in versions if version.tags.get(PRODUCTION_TAG) == PRODUCTION_VALUE
    ]
    return max(marked, key=lambda item: int(item.version)) if marked else None


def _nested_tag_metrics(tags: dict[str, str]) -> dict[str, Any]:
    """Rebuild evaluation metric nesting from tags written by ShopTune's registry helper."""
    result: dict[str, Any] = {"tasks": {}, "system": {}}
    for tag, raw_value in tags.items():
        prefix = "eval."
        if not tag.startswith(prefix):
            continue
        path = tag[len(prefix) :].split(".")
        if path[0] not in {"tasks", "system"}:
            continue
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(number) or path[-1] == "ci_95":
            continue
        target = result
        for key in path[:-1]:
            child = target.setdefault(key, {})
            if not isinstance(child, dict):
                break
            target = child
        else:
            target[path[-1]] = number
    return result


def _artifact_metrics(client: Any, run_id: str) -> dict[str, Any] | None:
    """Find and download a metrics.json artifact from an MLflow run."""
    pending = [""]
    while pending:
        directory = pending.pop()
        for artifact in client.list_artifacts(run_id, path=directory or None):
            if artifact.is_dir:
                pending.append(artifact.path)
            elif Path(artifact.path).name == "metrics.json":
                local_path = client.download_artifacts(run_id, artifact.path)
                return load_metrics(local_path)
    return None


def _metrics_for_version(client: Any, version: Any) -> dict[str, Any] | None:
    if version.run_id:
        artifact_metrics = _artifact_metrics(client, version.run_id)
        if artifact_metrics is not None:
            return artifact_metrics
    tagged_metrics = _nested_tag_metrics(dict(version.tags))
    return tagged_metrics if any(tagged_metrics[key] for key in ("tasks", "system")) else None


def _configured_thresholds() -> tuple[float, float, Path]:
    config = load_config()
    quality = float(config.eval.regression_threshold)
    latency = float(config.eval.latency_increase_threshold)
    production_path = Path(str(config.eval.production_metrics_path)).expanduser()
    if not math.isfinite(quality) or not 0 <= quality < 1:
        raise ValueError("Configured quality regression threshold must be finite and in [0, 1)")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError("Configured regression thresholds are invalid")
    return quality, latency, production_path


def resolve_production_metrics(path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Resolve the tagged production registry version, then use the configured local fallback."""
    configured_path = Path(str(load_config().eval.production_metrics_path)).expanduser()
    local_path = Path(path).expanduser() if path else configured_path
    try:
        _configure_mlflow()
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        version = _production_version(client, MODEL_NAME)
        if version is not None:
            metrics = _metrics_for_version(client, version)
            if metrics is not None:
                return metrics, f"MLflow {MODEL_NAME} v{version.version}"
    except Exception as error:
        if not local_path.is_file():
            raise RuntimeError(
                "Could not read the production registry and no local metrics fallback exists: "
                f"{error}"
            ) from error
    return load_metrics(local_path), str(local_path)


def _gate_paths(candidate_path: str, production_path: str | None) -> tuple[GateResult, str]:
    production, source = resolve_production_metrics(production_path)
    candidate = load_metrics(candidate_path)
    quality_threshold, latency_threshold, _ = _configured_thresholds()
    return (
        evaluate_gate(
            production,
            candidate,
            quality_drop_threshold=quality_threshold,
            latency_increase_threshold=latency_threshold,
        ),
        source,
    )


@app.command()
def gate(
    candidate: str = typer.Option(
        ..., help="Candidate metrics.json path or its containing directory."
    ),
    production_metrics: str | None = typer.Option(
        None,
        help="Local production metrics fallback when no production registry version is available.",
    ),
) -> None:
    """Print the regression table and exit 1 when candidate metrics fail."""
    result, source = _gate_paths(candidate, production_metrics)
    typer.echo(f"Production metrics: {source}")
    typer.echo(format_gate_table(result))
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def promote(
    version: str | None = typer.Option(
        None, help="Candidate MLflow model version; defaults to newest non-production version."
    ),
    production_metrics: str | None = typer.Option(
        None, help="Local production metrics fallback when no production version is tagged."
    ),
) -> None:
    """Run the gate and tag the requested candidate version as production only on pass."""
    _configure_mlflow()
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if version is None:
        candidates = [
            item for item in versions if item.tags.get(PRODUCTION_TAG) != PRODUCTION_VALUE
        ]
        selected = max(candidates, key=lambda item: int(item.version)) if candidates else None
    else:
        selected = next((item for item in versions if str(item.version) == str(version)), None)
    if selected is None:
        target = version or "latest non-production"
        raise typer.BadParameter(f"MLflow model {MODEL_NAME} candidate {target} was not found")
    candidate_metrics = _metrics_for_version(client, selected)
    if candidate_metrics is None:
        raise typer.BadParameter(
            f"Candidate version {version} has no usable metrics.json or metric tags"
        )
    production, source = resolve_production_metrics(production_metrics)
    quality_threshold, latency_threshold, _ = _configured_thresholds()
    result = evaluate_gate(
        production,
        candidate_metrics,
        quality_drop_threshold=quality_threshold,
        latency_increase_threshold=latency_threshold,
    )
    typer.echo(f"Production metrics: {source}")
    typer.echo(format_gate_table(result))
    if not result.passed:
        raise typer.Exit(code=1)
    previous = _production_version(client, MODEL_NAME)
    selected_version = str(selected.version)
    client.set_model_version_tag(MODEL_NAME, selected_version, PRODUCTION_TAG, PRODUCTION_VALUE)
    if previous is not None and str(previous.version) != selected_version:
        client.set_model_version_tag(MODEL_NAME, str(previous.version), PRODUCTION_TAG, "archived")
    typer.echo(f"Promoted {MODEL_NAME} version {selected_version} to production.")


if __name__ == "__main__":
    app()

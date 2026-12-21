"""Detect distribution changes in recent ShopTune inputs using Population Stability Index."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import typer
from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.utils.config import load_config

logger = logging.getLogger("shoptune.monitoring.drift")
app = typer.Typer(
    no_args_is_help=True, help="Compare recent live inputs with the training input distribution."
)


def _psi_from_counts(expected: Counter[Any], actual: Counter[Any], bins: list[Any]) -> float:
    """Compute PSI as sum((actual% - expected%) * ln(actual% / expected%)).

    Small additive smoothing keeps empty bins finite and makes unseen categories
    contribute a strong but bounded drift signal.
    """
    if not expected or not actual:
        raise ValueError("PSI requires non-empty expected and actual populations")
    epsilon = 1e-6
    expected_total = sum(expected.values()) + epsilon * len(bins)
    actual_total = sum(actual.values()) + epsilon * len(bins)
    score = 0.0
    for key in bins:
        expected_share = (expected[key] + epsilon) / expected_total
        actual_share = (actual[key] + epsilon) / actual_total
        score += (actual_share - expected_share) * math.log(actual_share / expected_share)
    return score


def population_stability_index(
    expected: list[float], actual: list[float], *, bin_edges: list[float]
) -> float:
    """Compare numeric samples using caller-supplied, shared histogram edges."""
    if not expected or not actual:
        raise ValueError("PSI requires non-empty expected and actual populations")
    if len(bin_edges) < 2 or any(
        left >= right for left, right in zip(bin_edges, bin_edges[1:], strict=False)
    ):
        raise ValueError("bin_edges must contain at least two increasing values")
    labels = list(range(len(bin_edges) + 1))

    def bucket(value: float) -> int:
        for index, edge in enumerate(bin_edges):
            if value < edge:
                return index
        return len(bin_edges)

    return _psi_from_counts(Counter(map(bucket, expected)), Counter(map(bucket, actual)), labels)


def categorical_population_stability_index(expected: list[str], actual: list[str]) -> float:
    """Compare categorical shares while including newly seen categories in both populations."""
    if not expected or not actual:
        raise ValueError("PSI requires non-empty expected and actual populations")
    categories = sorted(set(expected) | set(actual))
    return _psi_from_counts(Counter(expected), Counter(actual), categories)


def _record_text(record: dict[str, Any]) -> str:
    """Extract the user-facing input text from training or feedback JSONL shapes."""
    value = record.get("input", record.get("text", record.get("request", "")))
    if isinstance(value, dict):
        return " ".join(str(item) for item in value.values() if item is not None)
    return value if isinstance(value, str) else str(value or "")


def _record_category(record: dict[str, Any]) -> str | None:
    """Read an available product category from metadata, input JSON, or Task A output."""
    candidates: list[Any] = []
    meta = record.get("meta")
    if isinstance(meta, dict):
        candidates.extend([meta.get("category"), meta.get("product_category")])
    for field in ("category", "product_category"):
        candidates.append(record.get(field))
    for field_name in ("input", "output", "request"):
        field_value = record.get(field_name)
        if isinstance(field_value, dict):
            candidates.extend([field_value.get("category"), field_value.get("product_category")])
        elif isinstance(field_value, str):
            try:
                parsed = json.loads(field_value)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict):
                candidates.extend([parsed.get("category"), parsed.get("product_category")])
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip().casefold()
    return None


def _read_live_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each live row must be a JSON object")
            records.append(row)
    return records


def _numeric_bins(values: list[float], bin_count: int = 10) -> list[float]:
    ordered = sorted(values)
    if ordered[0] == ordered[-1]:
        return [ordered[0] - 0.5, ordered[0] + 0.5]
    edges = sorted(
        {ordered[round((len(ordered) - 1) * index / bin_count)] for index in range(1, bin_count)}
    )
    if not edges:
        edges = [ordered[0] + 0.5]
    return edges


def _share_bins() -> list[float]:
    return [0.001, 0.01, 0.05, 0.2, 0.5]


def compare_records(
    training_records: list[dict[str, Any]],
    live_records: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Calculate PSI for input lengths, available product categories, and non-ASCII shares."""
    if not training_records or not live_records:
        raise ValueError("training and live input files must both contain records")
    training_text = [_record_text(record) for record in training_records]
    live_text = [_record_text(record) for record in live_records]
    length_edges = _numeric_bins([float(len(text)) for text in training_text])
    non_ascii_edges = _share_bins()
    training_categories = [
        category for record in training_records if (category := _record_category(record))
    ]
    live_categories = [
        category for record in live_records if (category := _record_category(record))
    ]

    input_length_psi = population_stability_index(
        [float(len(text)) for text in training_text],
        [float(len(text)) for text in live_text],
        bin_edges=length_edges,
    )
    training_non_ascii = [
        sum(ord(char) > 127 for char in text) / max(len(text), 1) for text in training_text
    ]
    live_non_ascii = [
        sum(ord(char) > 127 for char in text) / max(len(text), 1) for text in live_text
    ]
    non_ascii_psi = population_stability_index(
        training_non_ascii, live_non_ascii, bin_edges=non_ascii_edges
    )
    category_psi = (
        categorical_population_stability_index(training_categories, live_categories)
        if training_categories and live_categories
        else None
    )
    values: dict[str, float | None] = {
        "input_length": input_length_psi,
        "category": category_psi,
        "non_ascii_share": non_ascii_psi,
    }
    metrics = {
        name: {
            "psi": psi_value,
            "threshold": thresholds[name],
            "drift_detected": psi_value is not None and psi_value > thresholds[name],
            "available": psi_value is not None,
        }
        for name, psi_value in values.items()
    }
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "training_count": len(training_records),
        "live_count": len(live_records),
        "metrics": metrics,
        "category_training_coverage": len(training_categories),
        "category_live_coverage": len(live_categories),
    }


def run_drift_check(
    training_path: str | Path,
    live_path: str | Path,
    report_dir: str | Path,
    thresholds: dict[str, float],
    *,
    report_date: str | None = None,
) -> Path:
    """Compare configured datasets, save a dated report, and warn on threshold crossings."""
    training_records = [example.model_dump(mode="json") for example in read_jsonl(training_path)]
    live_records = _read_live_records(Path(live_path))
    report = compare_records(training_records, live_records, thresholds)
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    date_name = report_date or datetime.now(UTC).date().isoformat()
    output_path = output_dir / f"{date_name}.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, metric in report["metrics"].items():
        if metric["drift_detected"]:
            logger.warning(
                "distribution drift threshold crossed: %s PSI %.4f > %.4f",
                name,
                metric["psi"],
                metric["threshold"],
            )
    return output_path


def _thresholds(config: DictConfig) -> dict[str, float]:
    configured = OmegaConf.to_container(config.monitoring.psi_thresholds, resolve=True)
    if not isinstance(configured, dict):
        raise ValueError("monitoring.psi_thresholds must be a mapping")
    expected = {"input_length", "category", "non_ascii_share"}
    if set(configured) != expected:
        raise ValueError(f"monitoring PSI thresholds must define {sorted(expected)}")
    configured_values = cast(dict[str, Any], configured)
    result: dict[str, float] = {key: float(configured_values[key]) for key in expected}
    if any(not math.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError("PSI thresholds must be finite and positive")
    return result


@app.command()
def check(
    live_path: str | None = typer.Option(None, help="Override configured feedback JSONL path."),
    training_path: str | None = typer.Option(None, help="Override processed training JSONL path."),
) -> None:
    """Compare live feedback inputs with the configured training set."""
    config = load_config()
    processed_dir = Path(str(config.data.processed_dir))
    output = run_drift_check(
        training_path or processed_dir / "train.jsonl",
        live_path or str(config.monitoring.live_input_path),
        str(config.monitoring.report_dir),
        _thresholds(config),
    )
    typer.echo(f"Drift report written to {output}")


if __name__ == "__main__":
    app()

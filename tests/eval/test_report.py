"""Tests for report generation from saved model metrics."""

import json
from pathlib import Path

import pytest

from shoptune.eval.report import generate_report, load_runs


def _write_metrics(path: Path, model: str, include_task_b: bool = True) -> None:
    tasks = {
        "attribute_extraction": {
            "json_validity_rate": {"value": 0.8, "ci_95": [0.7, 0.9]},
            "schema_validity_rate": {"value": 0.6, "ci_95": [0.5, 0.7]},
            "exact_match_rate": {"value": 0.3, "ci_95": [0.2, 0.4]},
            "hallucinated_value_rate": {"value": 0.1, "ci_95": [0.0, 0.2]},
            "per_attribute": {
                "brand": {
                    "precision": {"value": 0.5, "ci_95": [0.4, 0.6]},
                    "recall": {"value": 0.4, "ci_95": [0.3, 0.5]},
                    "f1": {"value": 0.44, "ci_95": [0.34, 0.54]},
                }
            },
        }
    }
    if include_task_b:
        tasks["search_relevance"] = {
            "schema_validity_rate": {"value": 1.0, "ci_95": [1.0, 1.0]},
            "overall_accuracy_including_invalid": {"value": 0.75, "ci_95": [0.6, 0.9]},
            "classification_on_valid_predictions": {
                "accuracy": {"value": 0.75, "ci_95": [0.6, 0.9]},
                "macro_f1": {"value": 0.7, "ci_95": [0.5, 0.85]},
                "ndcg_at_10": {"value": 0.8, "ci_95": [0.65, 0.95]},
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "model": model,
                "split": "test",
                "config": {
                    "eval": {
                        "nli_enabled": False,
                        "judge_model_name": None,
                        "input_price_per_1k_tokens": None,
                        "output_price_per_1k_tokens": None,
                    }
                },
                "tasks": tasks,
                "system": {
                    "latency_p50_seconds": {"value": 1.2, "ci_95": [1.0, 1.4]},
                    "latency_p95_seconds": {"value": 2.4, "ci_95": [2.0, 2.8]},
                    "mean_tokens_per_second": {"value": 10.0, "ci_95": [8.0, 12.0]},
                    "estimated_cost_per_1k_requests": None,
                },
            }
        ),
        encoding="utf-8",
    )


def test_generate_report_includes_cis_notes_and_task_charts(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_metrics(runs_dir / "model-a" / "metrics.json", "model-a")
    _write_metrics(runs_dir / "model-b" / "metrics.json", "model-b", include_task_b=False)
    _write_metrics(
        runs_dir / "model-a-lora" / "metrics.json",
        "model-a + LoRA (run-123)",
    )
    output_path = tmp_path / "reports" / "results.md"
    charts_dir = tmp_path / "reports" / "charts"

    result = generate_report(runs_dir, output_path, charts_dir)

    report = result.read_text(encoding="utf-8")
    assert "| model-a | test |" in report
    assert "| model-a + LoRA (run-123) | test |" in report
    assert "80.0% (95% CI: 70.0-90.0%)" in report
    assert "44.0% (95% CI: 34.0-54.0%)" in report
    assert "no labeled rows for this task" in report
    assert "input and output token prices are not configured" in report
    assert "Detailed Task A per-attribute precision/recall" in report
    assert {path.name for path in charts_dir.glob("*.png")} == {
        "task_a_metrics.png",
        "task_b_metrics.png",
        "task_c_metrics.png",
    }
    assert all(path.stat().st_size > 0 for path in charts_dir.glob("*.png"))


def test_load_runs_requires_at_least_one_metrics_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No metrics files"):
        load_runs(tmp_path / "empty")


def test_load_runs_rejects_malformed_run_schema(tmp_path: Path) -> None:
    metrics_path = tmp_path / "run" / "metrics.json"
    metrics_path.parent.mkdir()
    metrics_path.write_text('{"model":"missing-task-data","split":"test"}', encoding="utf-8")

    with pytest.raises(ValueError, match="tasks and system"):
        load_runs(tmp_path)

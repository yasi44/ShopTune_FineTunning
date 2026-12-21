"""Tests for candidate promotion quality and latency checks."""

from pathlib import Path

from shoptune.eval.regression_gate import evaluate_gate, format_gate_table, load_metrics


def _metrics(*, exact_match: float = 0.8, accuracy: float = 0.75, latency_p95: float = 1.0) -> dict:
    return {
        "tasks": {
            "attribute_extraction": {"exact_match_rate": exact_match},
            "search_relevance": {"overall_accuracy_including_invalid": accuracy},
        },
        "system": {"latency_p95_seconds": latency_p95},
    }


def test_gate_passes_when_quality_and_latency_are_within_limits():
    result = evaluate_gate(
        _metrics(),
        _metrics(exact_match=0.79, accuracy=0.74, latency_p95=1.2),
    )
    assert result.passed
    assert "**Gate: PASS**" in format_gate_table(result)


def test_gate_fails_when_a_quality_metric_drops_more_than_two_points():
    result = evaluate_gate(_metrics(), _metrics(exact_match=0.77))
    assert not result.passed
    assert any(row.name == "Task A exact match" and row.status == "FAIL" for row in result.rows)
    assert "**Gate: FAIL**" in format_gate_table(result)


def test_gate_fails_when_latency_increases_more_than_twenty_percent():
    result = evaluate_gate(_metrics(), _metrics(latency_p95=1.21))
    assert not result.passed
    assert result.rows[-1].name == "System p95 latency"
    assert result.rows[-1].status == "FAIL"


def test_missing_candidate_metric_fails_and_metric_missing_from_both_is_skipped():
    production = _metrics()
    candidate = _metrics()
    candidate["tasks"]["attribute_extraction"].pop("exact_match_rate")
    result = evaluate_gate(production, candidate)
    exact_match = next(row for row in result.rows if row.name == "Task A exact match")
    assert not result.passed
    assert exact_match.status == "FAIL"
    assert exact_match.detail == "missing from candidate"

    candidate["tasks"]["attribute_extraction"].pop("hallucinated_value_rate", None)
    hallucination = next(row for row in result.rows if row.name == "Task A hallucinated values")
    assert hallucination.status == "SKIP"


def test_gate_fails_when_p95_latency_is_missing():
    production = _metrics()
    candidate = _metrics()
    candidate["system"].pop("latency_p95_seconds")
    result = evaluate_gate(production, candidate)
    latency = next(row for row in result.rows if row.name == "System p95 latency")
    assert not result.passed
    assert latency.status == "FAIL"
    assert latency.detail == "missing from candidate"


def test_deliberately_worse_fixture_fails_against_committed_ci_baseline():
    fixture_dir = Path(__file__).resolve().parents[1] / "fixtures"
    baseline = load_metrics(fixture_dir / "baseline_metrics.json")
    worse = load_metrics(fixture_dir / "worse_metrics.json")
    result = evaluate_gate(baseline, worse)
    assert not result.passed
    assert result.rows[-1].name == "System p95 latency"
    assert result.rows[-1].status == "FAIL"

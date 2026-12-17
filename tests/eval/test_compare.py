"""Tests for paired bootstrap model comparisons using saved fake predictions."""

import pytest

from shoptune.eval.compare import compare_prediction_rows


def _prediction(example_id: str, raw_prediction: str) -> dict[str, object]:
    return {
        "id": example_id,
        "task": "search_relevance",
        "input": '{"query":"blue shirt","product":"Blue shirt"}',
        "gold_output": '{"label":"exact","reason":"Matches."}',
        "raw_prediction": raw_prediction,
        "latency_seconds": 1.0,
        "tokens_per_second_estimate": 10.0,
    }


def test_paired_bootstrap_marks_constant_improvement_significant() -> None:
    rows_a = [
        _prediction(f"e-{index}", '{"label":"irrelevant","reason":"No."}') for index in range(8)
    ]
    rows_b = [_prediction(f"e-{index}", '{"label":"exact","reason":"Yes."}') for index in range(8)]

    results = compare_prediction_rows(rows_a, rows_b, bootstrap_samples=100, seed=5)

    accuracy = next(item for item in results if item["metric"] == "B accuracy (incl. invalid)")
    assert accuracy["paired_count"] == 8
    assert accuracy["delta_b_minus_a"] == 1.0
    assert accuracy["ci_95"] == (1.0, 1.0)
    assert accuracy["significant"] is True


def test_paired_bootstrap_marks_zero_centered_difference_not_significant() -> None:
    rows_a = [
        _prediction("e-1", '{"label":"irrelevant","reason":"No."}'),
        _prediction("e-2", '{"label":"exact","reason":"Yes."}'),
    ]
    rows_b = [
        _prediction("e-1", '{"label":"exact","reason":"Yes."}'),
        _prediction("e-2", '{"label":"irrelevant","reason":"No."}'),
    ]

    results = compare_prediction_rows(rows_a, rows_b, bootstrap_samples=100, seed=7)

    accuracy = next(item for item in results if item["metric"] == "B accuracy (incl. invalid)")
    assert accuracy["delta_b_minus_a"] == 0.0
    assert accuracy["ci_95"][0] <= 0.0 <= accuracy["ci_95"][1]
    assert accuracy["significant"] is False


def test_paired_bootstrap_requires_matching_example_ids() -> None:
    with pytest.raises(ValueError, match="identical example IDs"):
        compare_prediction_rows(
            [_prediction("a", '{"label":"exact","reason":"Yes."}')],
            [_prediction("b", '{"label":"exact","reason":"Yes."}')],
            bootstrap_samples=10,
        )

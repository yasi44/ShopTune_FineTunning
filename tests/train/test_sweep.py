"""Tests for SFT sweep search-space construction and validation scoring."""

import pytest

from shoptune.train.sweep import generate_search_space, score_task_metrics


def test_generate_search_space_has_all_twelve_unique_combinations() -> None:
    """The Optuna grid covers every specified rank, LR, and task mix once."""
    combinations = generate_search_space()

    assert len(combinations) == 12
    assert (
        len({(item["rank"], item["learning_rate"], item["task_mix"]) for item in combinations})
        == 12
    )
    assert {item["rank"] for item in combinations} == {8, 16, 64}
    assert {item["learning_rate"] for item in combinations} == {1e-4, 2e-4}
    assert {item["task_mix"] for item in combinations} == {"equal", "weighted"}


def test_score_task_metrics_returns_weighted_mean_for_fake_results() -> None:
    """The combined score averages each task's configured headline metric."""
    fake_results = {
        "attribute_extraction": {"exact_match_rate": 0.6},
        "search_relevance": {
            "classification_on_valid_predictions": {"macro_f1": 0.8},
        },
        "grounded_qa": {"faithfulness": 0.4},
    }

    score = score_task_metrics(
        fake_results,
        {
            "attribute_extraction": 2.0,
            "search_relevance": 1.0,
            "grounded_qa": 1.0,
        },
    )

    assert score == pytest.approx(0.6)


def test_score_task_metrics_rejects_missing_task_metric() -> None:
    """A missing metric cannot silently shrink the set of scored tasks."""
    with pytest.raises(ValueError, match="Missing main metric grounded_qa.faithfulness"):
        score_task_metrics(
            {
                "attribute_extraction": {"exact_match_rate": 0.6},
                "search_relevance": {
                    "classification_on_valid_predictions": {"macro_f1": 0.8},
                },
            },
            {"attribute_extraction": 1, "search_relevance": 1, "grounded_qa": 1},
        )

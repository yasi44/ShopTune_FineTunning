"""Tests for hand-computed search-relevance metrics."""

import math

from shoptune.eval.metrics_relevance import compute_relevance_metrics


def test_perfect_classification_and_ranking_saves_png(tmp_path) -> None:
    metrics = compute_relevance_metrics(
        gold_labels=["exact", "substitute", "complement", "irrelevant"],
        predicted_labels=["exact", "substitute", "complement", "irrelevant"],
        query_ids=["query-a", "query-a", "query-b", "query-b"],
        confusion_matrix_path=tmp_path / "relevance.png",
    )

    # Every class is correct, so accuracy and macro-F1 are both 1.
    assert metrics.accuracy == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.confusion_matrix == (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )
    # Both queries are ordered exactly as their gold relevance, so NDCG@10 is 1.
    assert metrics.ndcg_at_10 == 1.0
    assert (tmp_path / "relevance.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_computes_macro_f1_and_ndcg_for_misordered_labels(tmp_path) -> None:
    metrics = compute_relevance_metrics(
        gold_labels=["exact", "substitute", "complement", "irrelevant"],
        predicted_labels=["exact", "complement", "substitute", "irrelevant"],
        query_ids=["one-query"] * 4,
        confusion_matrix_path=tmp_path / "relevance.png",
    )

    # Two of four labels match, so accuracy is 1/2. Class F1 values are 1, 0, 0, 1:
    # their unweighted mean is macro-F1 = 1/2.
    assert metrics.accuracy == 0.5
    assert metrics.macro_f1 == 0.5
    # Ranking gains are 3, 2, 1, 0; swapping the middle two gives the DCG below.
    expected_ndcg = (3 + 1 / math.log2(3) + 2 / math.log2(4)) / (
        3 + 2 / math.log2(3) + 1 / math.log2(4)
    )
    assert metrics.ndcg_at_10 == expected_ndcg

"""Tests for drift detection's population stability calculations."""

import pytest

from shoptune.monitoring.drift import (
    categorical_population_stability_index,
    compare_records,
    population_stability_index,
)


def test_identical_numeric_distributions_have_near_zero_psi():
    samples = [1, 2, 3, 4, 5, 6, 7, 8]
    score = population_stability_index(
        samples,
        samples.copy(),
        bin_edges=[2.5, 4.5, 6.5],
    )
    assert score == pytest.approx(0.0, abs=1e-9)


def test_shifted_category_distribution_exceeds_significant_drift_threshold():
    expected = ["apparel"] * 50 + ["beauty"] * 50
    actual = ["electronics"] * 95 + ["beauty"] * 5
    assert categorical_population_stability_index(expected, actual) > 0.2


def test_shifted_input_lengths_exceed_threshold_even_when_training_lengths_are_constant():
    training = [{"input": "shirt"} for _ in range(20)]
    live = [{"input": "a much longer product description"} for _ in range(20)]
    report = compare_records(
        training,
        live,
        {"input_length": 0.2, "category": 0.2, "non_ascii_share": 0.2},
    )
    assert report["metrics"]["input_length"]["psi"] > 0.2

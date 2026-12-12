"""Tests for bootstrap confidence intervals."""

import pytest

from shoptune.eval.stats import bootstrap_ci


def test_bootstrap_ci_contains_mean_and_is_reproducible() -> None:
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]

    mean_score, (lower, upper) = bootstrap_ci(scores, n=1000, seed=17)

    assert mean_score == 3.0
    assert lower <= mean_score <= upper
    assert bootstrap_ci(scores, n=1000, seed=17) == (mean_score, (lower, upper))


def test_bootstrap_ci_rejects_empty_scores() -> None:
    with pytest.raises(ValueError, match="at least one score"):
        bootstrap_ci([])

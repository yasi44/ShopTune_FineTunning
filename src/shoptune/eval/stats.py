"""Statistical utilities for evaluation metrics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from math import ceil, floor, isfinite
from statistics import mean


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower_index = floor(position)
    upper_index = ceil(position)
    fraction = position - lower_index
    return sorted_values[lower_index] * (1 - fraction) + sorted_values[upper_index] * fraction


def bootstrap_ci(
    per_example_scores: Sequence[float],
    n: int = 1000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    """Return the sample mean and percentile bootstrap 95% confidence interval.

    Each bootstrap replicate resamples the observed examples with replacement
    and computes their mean. The interval is the 2.5th to 97.5th percentile of
    those replicate means.
    """
    if not per_example_scores:
        raise ValueError("Bootstrap confidence intervals require at least one score")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if any(
        isinstance(score, bool) or not isinstance(score, int | float) or not isfinite(score)
        for score in per_example_scores
    ):
        raise ValueError("Per-example scores must be finite numbers")

    scores = [float(score) for score in per_example_scores]
    random_generator = random.Random(seed)
    bootstrap_means = sorted(
        mean(random_generator.choices(scores, k=len(scores))) for _ in range(n)
    )
    return mean(scores), (
        _percentile(bootstrap_means, 0.025),
        _percentile(bootstrap_means, 0.975),
    )

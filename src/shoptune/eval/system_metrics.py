"""Per-request latency, throughput, and estimated inference cost tracking."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, floor
from time import perf_counter
from typing import TypeVar

R = TypeVar("R")


@dataclass(frozen=True)
class RequestMeasurement:
    """Timing and token counts recorded for one successful request."""

    latency_seconds: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower_index = floor(position)
    upper_index = ceil(position)
    fraction = position - lower_index
    return ordered[lower_index] * (1 - fraction) + ordered[upper_index] * fraction


def _validate_token_count(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


class SystemMetrics:
    """Wrap requests and aggregate their latency, throughput, and estimated cost.

    Prices are USD per 1,000 tokens. Cost per 1,000 requests is estimated from
    average input and output tokens per recorded request.
    """

    def __init__(
        self,
        input_price_per_1k_tokens: float | None = None,
        output_price_per_1k_tokens: float | None = None,
    ) -> None:
        if (input_price_per_1k_tokens is None) != (output_price_per_1k_tokens is None):
            raise ValueError("Configure both input and output token prices, or neither")
        for name, price in (
            ("input_price_per_1k_tokens", input_price_per_1k_tokens),
            ("output_price_per_1k_tokens", output_price_per_1k_tokens),
        ):
            if price is None:
                continue
            if (
                isinstance(price, bool)
                or not isinstance(price, int | float)
                or not math.isfinite(price)
                or price < 0
            ):
                raise ValueError(f"{name} must be a finite, non-negative price")
        self.input_price_per_1k_tokens = (
            float(input_price_per_1k_tokens) if input_price_per_1k_tokens is not None else None
        )
        self.output_price_per_1k_tokens = (
            float(output_price_per_1k_tokens) if output_price_per_1k_tokens is not None else None
        )
        self._measurements: list[RequestMeasurement] = []

    def measure_request(
        self,
        request: Callable[[], R],
        *,
        input_tokens: int,
        output_token_counter: Callable[[R], int],
    ) -> R:
        """Time a request, record token throughput, and return its original result."""
        _validate_token_count(input_tokens, "input_tokens")
        started = perf_counter()
        result = request()
        latency_seconds = perf_counter() - started
        if latency_seconds <= 0:
            raise RuntimeError("Request timer measured a non-positive latency")

        output_tokens = output_token_counter(result)
        _validate_token_count(output_tokens, "output_tokens")
        self._measurements.append(
            RequestMeasurement(
                latency_seconds=latency_seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tokens_per_second=output_tokens / latency_seconds,
            )
        )
        return result

    @property
    def measurements(self) -> tuple[RequestMeasurement, ...]:
        """Return the immutable per-request measurements recorded so far."""
        return tuple(self._measurements)

    @property
    def p50_latency_seconds(self) -> float | None:
        """Return the median request latency, or ``None`` before any requests."""
        return _percentile(
            [measurement.latency_seconds for measurement in self._measurements],
            0.50,
        )

    @property
    def p95_latency_seconds(self) -> float | None:
        """Return the 95th percentile request latency, or ``None`` if empty."""
        return _percentile(
            [measurement.latency_seconds for measurement in self._measurements],
            0.95,
        )

    @property
    def mean_tokens_per_second(self) -> float | None:
        """Return mean per-request output throughput, or ``None`` if empty."""
        if not self._measurements:
            return None
        return sum(measurement.tokens_per_second for measurement in self._measurements) / len(
            self._measurements
        )

    @property
    def estimated_cost_per_1k_requests(self) -> float | None:
        """Estimate USD cost for 1,000 requests at the observed token usage."""
        input_price = self.input_price_per_1k_tokens
        output_price = self.output_price_per_1k_tokens
        if not self._measurements or input_price is None or output_price is None:
            return None
        mean_input_tokens = sum(
            measurement.input_tokens for measurement in self._measurements
        ) / len(self._measurements)
        mean_output_tokens = sum(
            measurement.output_tokens for measurement in self._measurements
        ) / len(self._measurements)
        return mean_input_tokens * input_price + mean_output_tokens * output_price

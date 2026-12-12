"""Tests for request timing, throughput, and cost estimation."""

import pytest

from shoptune.eval.system_metrics import SystemMetrics


def test_records_latency_throughput_and_estimated_cost() -> None:
    metrics = SystemMetrics(
        input_price_per_1k_tokens=0.01,
        output_price_per_1k_tokens=0.02,
    )
    first_result = metrics.measure_request(
        lambda: "first response",
        input_tokens=100,
        output_token_counter=lambda response: len(response.split()),
    )
    second_result = metrics.measure_request(
        lambda: "second response has four",
        input_tokens=300,
        output_token_counter=lambda response: len(response.split()),
    )

    assert first_result == "first response"
    assert second_result == "second response has four"
    assert len(metrics.measurements) == 2
    assert all(sample.latency_seconds > 0 for sample in metrics.measurements)
    assert metrics.measurements[0].tokens_per_second > 0
    assert metrics.mean_tokens_per_second is not None
    assert metrics.p50_latency_seconds is not None
    assert metrics.p95_latency_seconds is not None
    assert metrics.p95_latency_seconds >= metrics.p50_latency_seconds
    # Average usage is 200 input and 3 output tokens/request:
    # 200 * $0.01 + 3 * $0.02 = $2.06 per 1,000 requests.
    assert metrics.estimated_cost_per_1k_requests == pytest.approx(2.06)


def test_cost_and_percentiles_are_undefined_before_requests() -> None:
    metrics = SystemMetrics(0.01, 0.02)

    assert metrics.p50_latency_seconds is None
    assert metrics.p95_latency_seconds is None
    assert metrics.mean_tokens_per_second is None
    assert metrics.estimated_cost_per_1k_requests is None

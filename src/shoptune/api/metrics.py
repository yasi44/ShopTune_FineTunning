"""Prometheus metrics and helpers for API inference instrumentation."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("shoptune_api_requests_total", "HTTP requests received", ["endpoint", "status"])
REQUEST_LATENCY = Histogram(
    "shoptune_api_request_duration_seconds", "HTTP request duration", ["endpoint"]
)
CACHE_EVENTS = Counter("shoptune_api_cache_events_total", "Response cache lookups", ["result"])
MODEL_CALL_LATENCY = Histogram(
    "shoptune_api_model_call_duration_seconds", "Model generation duration", ["task"]
)
JSON_VALIDITY = Counter(
    "shoptune_api_json_outputs_total", "Task A/B outputs by schema validity", ["task", "result"]
)
QA_RESPONSES = Counter("shoptune_api_qa_responses_total", "Task C responses", ["result"])
INJECTION_FLAGS = Counter(
    "shoptune_api_injection_flags_total", "Flagged injection inputs", ["endpoint"]
)
FALLBACKS = Counter("shoptune_api_fallbacks_total", "Model fallback generations", ["task"])


def metrics_payload() -> bytes:
    """Return the current process metrics in Prometheus text exposition format."""
    return generate_latest()


def metrics_content_type() -> str:
    """Return the canonical Prometheus exposition content type."""
    return CONTENT_TYPE_LATEST

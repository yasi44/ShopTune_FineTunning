"""Tests for model retries, timeouts, and fallback outcomes."""

from __future__ import annotations

import threading

from shoptune.api.resilience import ResilientModelClient


def test_model_errors_retry_with_exponential_backoff_then_fallback() -> None:
    class DownModel:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, _task: str, _prompt: str) -> str:
            self.calls += 1
            raise ConnectionError("model server unavailable")

    primary = DownModel()
    delays: list[float] = []
    client = ResilientModelClient(
        primary,
        lambda task, prompt: f"fallback:{task}:{prompt}",
        max_retries=2,
        backoff_seconds=0.1,
        sleeper=delays.append,
    )

    outcome = client.generate("A", "product text")

    assert outcome.value == "fallback:A:product text"
    assert outcome.fallback_used is True
    assert primary.calls == 3
    assert delays == [0.1, 0.2]


def test_request_timeout_uses_fallback() -> None:
    finished = threading.Event()

    class SlowModel:
        def generate(self, _task: str, _prompt: str) -> str:
            finished.wait(timeout=0.05)
            return "late model response"

    client = ResilientModelClient(
        SlowModel(),
        lambda _task, _prompt: "fallback response",
        timeout_seconds=0.001,
        max_retries=0,
    )

    outcome = client.generate("C", "question")

    assert outcome.value == "fallback response"
    assert outcome.fallback_used is True
    finished.set()

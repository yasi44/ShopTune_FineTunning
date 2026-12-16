"""Tests for teacher HTTP behavior and catalog fact-block conversion."""

from __future__ import annotations

import json
from typing import Any

import pytest

from shoptune.data.catalog import build_fact_blocks, extract_fact_block, stable_fact_id
from shoptune.data.teacher import TeacherClient


class MockResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise json.JSONDecodeError("invalid JSON", "", 0)
        return self._payload


class SequenceHTTPClient:
    def __init__(self, responses: list[MockResponse]) -> None:
        self.responses = responses
        self.calls = 0

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout: float,
    ) -> MockResponse:
        del url, json, timeout
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def successful_payload(content: str = "Blue cotton shirt.") -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
    }


def test_teacher_retries_then_succeeds(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("shoptune.data.teacher.time.sleep", lambda seconds: None)
    http = SequenceHTTPClient(
        [
            MockResponse(500),
            MockResponse(503),
            MockResponse(200, successful_payload()),
        ]
    )
    client = TeacherClient(
        base_url="http://teacher.test/v1",
        model="test-model",
        cache_dir=tmp_path / "cache",
        max_retries=3,
        backoff_seconds=0.01,
        input_price_per_1k_tokens=1.0,
        output_price_per_1k_tokens=2.0,
        http_client=http,
    )

    assert client.generate("What color?") == "Blue cotton shirt."
    assert http.calls == 3
    assert client.total_input_tokens == 20
    assert client.total_output_tokens == 5
    assert client.total_cost_usd == pytest.approx(0.03)


def test_teacher_cache_hit_avoids_second_http_call(tmp_path) -> None:
    http = SequenceHTTPClient([MockResponse(200, successful_payload("Cached answer"))])
    client = TeacherClient(
        base_url="http://teacher.test/v1",
        model="test-model",
        cache_dir=tmp_path / "cache",
        http_client=http,
    )

    first = client.generate("Repeated question")
    second = client.generate("Repeated question")

    assert first == "Cached answer"
    assert second == "Cached answer"
    assert http.calls == 1


def test_catalog_fact_block_has_labels_and_stable_ids(tmp_path) -> None:
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        json.dumps(
            {
                "product_id": "P-1",
                "facts": ("Title: Blue Cotton Shirt\nBrand: Acme\nMain category: Clothing"),
                "Details": {
                    "Brand": "Acme",
                    "Color": "Blue",
                    "Material": "Cotton",
                    "Size": "Large",
                },
                "Features": "Machine washable; Relaxed fit",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    block = build_fact_blocks(catalog)[0]
    labels = [fact["label"] for fact in block["facts"]]

    assert block["product_id"] == "P-1"
    assert labels == ["title", "brand", "color", "material", "size", "bullet", "bullet"]
    assert all(fact["fact_id"] for fact in block["facts"])
    assert block["facts"][0]["fact_id"] == stable_fact_id(
        "P-1",
        "title",
        "Blue Cotton Shirt",
    )
    assert len({fact["fact_id"] for fact in block["facts"]}) == len(block["facts"])


def test_catalog_uses_features_and_deduplicates_bullets() -> None:
    block = extract_fact_block(
        {
            "product_id": "P-2",
            "title": "Acme Mug",
            "brand": "Acme",
            "Features": ["Dishwasher safe", "Dishwasher safe", "12 oz"],
        }
    )

    bullets = [fact["value"] for fact in block["facts"] if fact["label"] == "bullet"]
    assert bullets == ["Dishwasher safe", "12 oz"]

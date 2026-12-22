"""Weighted ShopTune API load tasks backed by the frozen processed test split."""

from __future__ import annotations

import csv
import json
import os
import random
import re
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_PATH = Path(
    os.getenv("SHOPTUNE_LOAD_TEST_DATA", str(PROJECT_ROOT / "data/processed/test.jsonl"))
)
_ASIN_PATTERN = re.compile(r"\bASIN\s*:\s*([A-Z0-9]{10})\b", re.IGNORECASE)
_CACHE_HITS = 0
_CACHE_MISSES = 0


def _load_test_records() -> list[dict[str, Any]]:
    """Load all unified examples from the configured frozen test JSONL file."""
    records: list[dict[str, Any]] = []
    try:
        with TEST_DATA_PATH.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{TEST_DATA_PATH}:{line_number}: invalid JSON") from error
                if isinstance(row, dict):
                    records.append(row)
    except OSError as error:
        raise RuntimeError(
            f"Cannot read load-test input data at {TEST_DATA_PATH}; run the data pipeline first."
        ) from error
    if not records:
        raise RuntimeError(f"Load-test input file is empty: {TEST_DATA_PATH}")
    return records


def _input_fields(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("input")
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"text": value}
        return parsed if isinstance(parsed, dict) else {"text": value}
    return {"text": str(value or "")}


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_as_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_as_text(item) for item in value.values())
    return str(value) if value is not None else ""


def _product_text(record: dict[str, Any]) -> str:
    """Flatten source product fields into the API's plain-text input shape."""
    fields = _input_fields(record)
    product_fields = [
        value
        for key, value in fields.items()
        if any(
            token in str(key).casefold() for token in ("product", "title", "description", "bullet")
        )
    ]
    selected = product_fields or list(fields.values())
    text = "\n".join(value for value in (_as_text(item) for item in selected) if value.strip())
    return text or _as_text(record.get("input")) or record.get("id", "load-test product")


def _relevance_input(record: dict[str, Any]) -> dict[str, str]:
    fields = _input_fields(record)
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    query = fields.get("query") or meta.get("query")
    query_text = _as_text(query).strip() or "product search"
    return {"query": query_text, "product": _product_text(record)}


def _qa_input(record: dict[str, Any]) -> dict[str, Any]:
    fields = _input_fields(record)
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    configured_product_id = os.getenv("LOAD_TEST_PRODUCT_ID", "").strip()
    product_id = configured_product_id or fields.get("product_id") or meta.get("product_id")
    if not isinstance(product_id, str) or not product_id.strip():
        match = _ASIN_PATTERN.search(_as_text(record.get("input")))
        product_id = match.group(1) if match else f"load-test-{record.get('id', 'product')}"
    question = fields.get("question") or fields.get("customer_question")
    return {
        "product_id": product_id,
        "question": _as_text(question).strip() or "What product details are available?",
        "top_k": 5,
    }


class ShopTuneUser(HttpUser):
    """Issue API requests with extraction/relevance/QA task weights of 50/30/20."""

    wait_time = between(0.1, 1.0)

    def on_start(self) -> None:
        records = _load_test_records()
        self.attributes = [row for row in records if row.get("task") == "attribute_extraction"]
        self.relevance = [row for row in records if row.get("task") == "search_relevance"]
        self.qa = [row for row in records if row.get("task") == "grounded_qa"]
        if not self.attributes:
            raise RuntimeError(f"No attribute_extraction rows found in {TEST_DATA_PATH}")
        if not self.relevance:
            raise RuntimeError(f"No search_relevance rows found in {TEST_DATA_PATH}")
        if not self.qa:
            # Some smoke test splits lack Task C; create QA prompts from a real catalog row.
            # Product text and any ASIN still come from the same frozen test JSONL file.
            self.qa = self.attributes

    @staticmethod
    def _choose(records: list[dict[str, Any]]) -> dict[str, Any]:
        # Reuse the first input regularly so Redis cache-hit metrics move during the run.
        return records[0] if random.random() < 0.4 else random.choice(records)

    @staticmethod
    def _record_cache_status(response: Any) -> None:
        global _CACHE_HITS, _CACHE_MISSES
        cache_status = response.headers.get("X-Cache", "").upper()
        if cache_status == "HIT":
            _CACHE_HITS += 1
        elif cache_status == "MISS":
            _CACHE_MISSES += 1

    @task(5)
    def extract_attributes(self) -> None:
        row = self._choose(self.attributes)
        response = self.client.post(
            "/v1/extract-attributes",
            json={"text": _product_text(row)},
            name="/v1/extract-attributes",
        )
        self._record_cache_status(response)

    @task(3)
    def grade_relevance(self) -> None:
        row = self._choose(self.relevance)
        response = self.client.post(
            "/v1/grade-relevance",
            json=_relevance_input(row),
            name="/v1/grade-relevance",
        )
        self._record_cache_status(response)

    @task(2)
    def answer_question(self) -> None:
        row = self._choose(self.qa)
        response = self.client.post(
            "/v1/answer-question",
            json=_qa_input(row),
            name="/v1/answer-question",
        )
        self._record_cache_status(response)


@events.test_start.add_listener
def reset_cache_counts(environment: Any, **kwargs: Any) -> None:
    """Start each Locust concurrency stage with fresh cache counters."""
    del environment, kwargs
    global _CACHE_HITS, _CACHE_MISSES
    _CACHE_HITS = 0
    _CACHE_MISSES = 0


@events.test_stop.add_listener
def write_cache_metrics(environment: Any, **kwargs: Any) -> None:
    """Write response-cache hit/miss counts to the CSV consumed by load_report."""
    del environment, kwargs
    output_path = os.getenv("LOAD_TEST_CACHE_CSV", "").strip()
    if not output_path:
        return
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    total = _CACHE_HITS + _CACHE_MISSES
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["users", "cache_hits", "cache_misses", "cache_hit_rate"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "users": os.getenv("LOAD_TEST_USERS", ""),
                "cache_hits": _CACHE_HITS,
                "cache_misses": _CACHE_MISSES,
                "cache_hit_rate": _CACHE_HITS / total if total else 0.0,
            }
        )

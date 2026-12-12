"""Extract and validate structured outputs returned by evaluated models."""

from __future__ import annotations

import json
from typing import TypeVar

from pydantic import ValidationError

from shoptune.data.schemas import ProductAttributes, RelevanceLabel

SchemaT = TypeVar("SchemaT", ProductAttributes, RelevanceLabel)


def extract_json_objects(raw_text: str) -> tuple[list[dict[str, object]], str | None]:
    """Extract complete JSON objects from model text and report syntax failures."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, object]] = []
    decode_errors: list[json.JSONDecodeError] = []

    for index, character in enumerate(raw_text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw_text, index)
        except json.JSONDecodeError as exc:
            decode_errors.append(exc)
            continue
        if isinstance(value, dict):
            candidates.append(value)

    if not candidates:
        if decode_errors:
            return [], f"Invalid JSON: {decode_errors[0].msg}"
        return [], "No JSON object found"
    return candidates, None


def parse_model_output(
    raw_text: str,
    schema: type[SchemaT],
) -> tuple[SchemaT | None, str | None]:
    """Find a JSON object in model text and validate it against a task schema.

    Args:
        raw_text: Model response, optionally surrounded by prose or code fences.
        schema: The Pydantic output schema to validate against.

    Returns:
        The validated schema instance and ``None``, or ``None`` and an error reason.
    """
    candidates, extraction_error = extract_json_objects(raw_text)
    if not candidates:
        return None, extraction_error

    validation_errors: list[str] = []
    for candidate in candidates:
        try:
            parsed = schema.model_validate(candidate)
        except ValidationError as exc:
            validation_errors.append(str(exc))
            continue
        return parsed, None

    return None, validation_errors[0]


def parse_product_attributes(
    raw_text: str,
) -> tuple[ProductAttributes | None, str | None]:
    """Parse model text as a Task A product-attributes response."""
    return parse_model_output(raw_text, ProductAttributes)


def parse_relevance_label(
    raw_text: str,
) -> tuple[RelevanceLabel | None, str | None]:
    """Parse model text as a Task B relevance-label response."""
    return parse_model_output(raw_text, RelevanceLabel)

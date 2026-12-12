"""Metrics for structured product-attribute extraction."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from json import JSONDecodeError

from pydantic import ValidationError

from shoptune.data.schemas import ProductAttributes
from shoptune.eval.parsing import extract_json_objects, parse_product_attributes

CORE_ATTRIBUTES = ("brand", "color", "material", "size", "category")


@dataclass(frozen=True)
class AttributeMetrics:
    """Precision, recall, and F1 plus the counts used to calculate them."""

    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class ExtractionMetrics:
    """Aggregate quality metrics for a set of Task A model responses."""

    json_validity_rate: float
    schema_validity_rate: float
    per_attribute: dict[str, AttributeMetrics]
    exact_match_rate: float
    hallucinated_value_rate: float


def _is_json_valid(raw_text: str) -> bool:
    """Return whether a response contains a syntactically valid JSON object."""
    try:
        json.loads(raw_text.strip())
    except JSONDecodeError:
        candidates, _ = extract_json_objects(raw_text)
        return bool(candidates)
    return True


def _attribute_values(attributes: ProductAttributes) -> dict[str, str | None]:
    values: dict[str, str | None] = {name: getattr(attributes, name) for name in CORE_ATTRIBUTES}
    values.update({f"extra.{name}": value for name, value in attributes.extra.items()})
    return values


def _score_attribute(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> AttributeMetrics:
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2 * true_positives / f1_denominator if f1_denominator else 0.0
    return AttributeMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def compute_extraction_metrics(
    raw_predictions: Sequence[str],
    gold_outputs: Sequence[str],
    input_texts: Sequence[str],
) -> ExtractionMetrics:
    """Compute JSON/schema validity and extraction quality for Task A.

    Gold outputs must be JSON strings valid under ``ProductAttributes``. Attribute
    scores use exact value matches; invalid predictions count as missing values.
    Hallucination rate is the fraction of non-null values in schema-valid
    predictions that do not occur in the corresponding input, case-insensitively.
    """
    count = len(raw_predictions)
    if count == 0:
        raise ValueError("Extraction metrics require at least one example")
    if len(gold_outputs) != count or len(input_texts) != count:
        raise ValueError("Predictions, gold outputs, and input texts must have equal lengths")

    gold_records: list[ProductAttributes] = []
    for index, output in enumerate(gold_outputs):
        try:
            gold_records.append(ProductAttributes.model_validate_json(output))
        except ValidationError as exc:
            raise ValueError(
                f"Gold output at index {index} is not valid ProductAttributes"
            ) from exc

    parsed_predictions: list[ProductAttributes | None] = []
    json_valid_count = 0
    for raw_prediction in raw_predictions:
        json_valid_count += _is_json_valid(raw_prediction)
        parsed, _ = parse_product_attributes(raw_prediction)
        parsed_predictions.append(parsed)

    schema_valid_count = sum(prediction is not None for prediction in parsed_predictions)
    exact_matches = sum(
        predicted is not None and predicted.model_dump() == gold.model_dump()
        for predicted, gold in zip(parsed_predictions, gold_records, strict=True)
    )

    gold_values = [_attribute_values(attributes) for attributes in gold_records]
    predicted_values = [
        _attribute_values(attributes) if attributes is not None else {}
        for attributes in parsed_predictions
    ]
    attribute_names = set(CORE_ATTRIBUTES)
    for values in gold_values + predicted_values:
        attribute_names.update(values)

    per_attribute: dict[str, AttributeMetrics] = {}
    for name in sorted(attribute_names):
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        for expected_values, actual_values in zip(gold_values, predicted_values, strict=True):
            expected = expected_values.get(name)
            actual = actual_values.get(name)
            if actual is not None:
                if actual == expected:
                    true_positives += 1
                else:
                    false_positives += 1
            if expected is not None and actual != expected:
                false_negatives += 1
        per_attribute[name] = _score_attribute(
            true_positives,
            false_positives,
            false_negatives,
        )

    predicted_value_count = 0
    hallucinated_value_count = 0
    for prediction, input_text in zip(parsed_predictions, input_texts, strict=True):
        if prediction is None:
            continue
        for value in _attribute_values(prediction).values():
            if value is None:
                continue
            predicted_value_count += 1
            if not value.strip() or value.casefold() not in input_text.casefold():
                hallucinated_value_count += 1

    return ExtractionMetrics(
        json_validity_rate=json_valid_count / count,
        schema_validity_rate=schema_valid_count / count,
        per_attribute=per_attribute,
        exact_match_rate=exact_matches / count,
        hallucinated_value_rate=(
            hallucinated_value_count / predicted_value_count if predicted_value_count else 0.0
        ),
    )

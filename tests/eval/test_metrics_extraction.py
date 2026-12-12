"""Tests for hand-computed Task A extraction metrics."""

import pytest

from shoptune.eval.metrics_extraction import compute_extraction_metrics


def test_computes_extraction_metrics_from_hand_calculated_examples() -> None:
    raw_predictions = [
        (
            '{"brand":"Acme","color":"red","material":null,"size":null,'
            '"category":"shirt","extra":{}}'
        ),
        (
            '{"brand":"Globex","color":"blue","material":"linen","size":null,'
            '"category":"mug","extra":{}}'
        ),
        (
            '{"brand":"Contoso","color":"green","material":null,"size":null,'
            '"category":[],"extra":{}}'
        ),
        '{"brand":"broken",',
    ]
    gold_outputs = [
        (
            '{"brand":"Acme","color":"red","material":null,"size":null,'
            '"category":"shirt","extra":{}}'
        ),
        (
            '{"brand":"Globex","color":"blue","material":"cotton","size":null,'
            '"category":"mug","extra":{}}'
        ),
        (
            '{"brand":"Contoso","color":"green","material":null,"size":null,'
            '"category":"towel","extra":{}}'
        ),
        ('{"brand":null,"color":null,"material":null,"size":null,"category":null,"extra":{}}'),
    ]
    input_texts = [
        "Acme red shirt",
        "Globex blue cotton mug",
        "Contoso green towel",
        "No product attributes here",
    ]

    metrics = compute_extraction_metrics(raw_predictions, gold_outputs, input_texts)

    # Three of four responses contain valid JSON; two satisfy the full schema.
    assert metrics.json_validity_rate == pytest.approx(3 / 4)
    assert metrics.schema_validity_rate == pytest.approx(2 / 4)
    # Exact objects: only the first prediction matches, so 1/4.
    assert metrics.exact_match_rate == pytest.approx(1 / 4)
    # Only "linen" is absent from the inputs: 1 hallucination among 7 predicted values.
    assert metrics.hallucinated_value_rate == pytest.approx(1 / 7)
    # Brand has 2 true positives, 0 false positives, and 1 false negative:
    # precision=1, recall=2/3, F1=4/5.
    assert metrics.per_attribute["brand"].precision == pytest.approx(1.0)
    assert metrics.per_attribute["brand"].recall == pytest.approx(2 / 3)
    assert metrics.per_attribute["brand"].f1 == pytest.approx(4 / 5)
    # Material has 0 true positives, 1 false positive, and 1 false negative.
    assert metrics.per_attribute["material"].precision == pytest.approx(0.0)
    assert metrics.per_attribute["material"].recall == pytest.approx(0.0)
    assert metrics.per_attribute["material"].f1 == pytest.approx(0.0)


def test_rejects_empty_or_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="at least one example"):
        compute_extraction_metrics([], [], [])

    with pytest.raises(ValueError, match="equal lengths"):
        compute_extraction_metrics(["{}"], [], ["product"])

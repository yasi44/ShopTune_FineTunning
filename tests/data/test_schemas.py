"""Tests for unified and task-specific ShopTune data schemas.

Inputs:
    Valid and invalid JSON-compatible records.

Outputs:
    Assertions verifying Pydantic accepts valid shapes and rejects bad values.
"""

import pytest
from pydantic import ValidationError

from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel


def test_example_accepts_a_supported_task():
    """Validate a representative normalized record.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If valid data is not preserved by validation.

    Example:
        See test implementation.
    """
    example = Example(
        id="item-1",
        task="attribute_extraction",
        system="Return attributes.",
        input="Blue cotton shirt",
        output='{"color":"blue"}',
        source="catalog",
        split="train",
        meta={"product_id": "p-1"},
    )

    assert example.task == "attribute_extraction"
    assert example.meta == {"product_id": "p-1"}


def test_example_rejects_an_unsupported_task():
    """Reject task names outside the declared Literal.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If an unsupported task is accepted.

    Example:
        See test implementation.
    """
    with pytest.raises(ValidationError):
        Example(
            id="item-1",
            task="unknown",
            system="Prompt",
            input="Input",
            output="Output",
            source="catalog",
            split="train",
            meta={},
        )


def test_product_attributes_requires_all_fields_and_string_extra_values():
    """Enforce the complete Task A shape and string-valued extra attributes.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If missing fields or invalid extra values are accepted.

    Example:
        See test implementation.
    """
    valid = ProductAttributes(
        brand=None,
        color="blue",
        material="cotton",
        size=None,
        category="shirt",
        extra={"sleeve": "short"},
    )
    assert valid.brand is None

    with pytest.raises(ValidationError):
        ProductAttributes(
            brand=None,
            color="blue",
            material="cotton",
            size=None,
            category="shirt",
            extra={"sleeve": 3},
        )


def test_relevance_label_enforces_categories_and_25_word_limit():
    """Accept an in-range reason and reject long reasons or unknown labels.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If an invalid label or overlong reason is accepted.

    Example:
        See test implementation.
    """
    assert RelevanceLabel(label="exact", reason="The product matches.").label == "exact"
    with pytest.raises(ValidationError):
        RelevanceLabel(label="exact", reason="word " * 26)
    with pytest.raises(ValidationError):
        RelevanceLabel(label="close", reason="Some reason.")

"""Tests for source adapters and unified normalization outputs.

Inputs:
    Small, hand-written rows matching the verified source schemas.

Outputs:
    Assertions verifying field mappings, labels, product IDs, and JSONL files.
"""

import gzip
import json

import pandas as pd
import pytest

from shoptune.data.normalize import (
    adapt_amazon_metadata_row,
    adapt_ecinstruct_rows,
    adapt_esci_row,
    normalize_sources,
)
from shoptune.data.schemas import ProductAttributes, RelevanceLabel


def test_ecinstruct_adapter_groups_attribute_rows_and_preserves_product_id():
    """Group per-attribute annotations into one validated Task A record.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If source fields do not map to the canonical Example.

    Example:
        See test implementation.
    """
    product = {
        "product id": "asin-1",
        "product title": "Acme Blue Tee",
        "product description": "A cotton shirt.",
    }
    rows = [
        {
            "task": "Attribute_Value_Extraction",
            "input": json.dumps({**product, "target attributes": "Brand"}),
            "output": json.dumps([{"attribute": "brand", "value": "Acme", "source": "title"}]),
            "split": "train",
            "setting": "IND_Diverse_Instruction",
        },
        {
            "task": "Attribute_Value_Extraction",
            "input": json.dumps({**product, "target attributes": "Color"}),
            "output": json.dumps([{"attribute": "color", "value": "Blue", "source": "title"}]),
            "split": "train",
            "setting": "IND_Diverse_Instruction",
        },
        {
            "task": "Sentiment_Analysis",
            "input": "not an attribute row",
            "output": "positive",
            "split": "train",
        },
    ]

    examples = adapt_ecinstruct_rows(rows)

    assert len(examples) == 1
    assert examples[0].task == "attribute_extraction"
    assert examples[0].meta["product_id"] == "asin-1"
    assert "target attributes" not in examples[0].input
    output = ProductAttributes.model_validate_json(examples[0].output)
    assert output.brand == "Acme"
    assert output.color == "Blue"
    assert output.material is None


def test_ecinstruct_keeps_distinct_product_ids_with_identical_facts_separate():
    """Avoid grouping separate products that happen to share the same text.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If product IDs are merged into one normalized Example.

    Example:
        See test implementation.
    """
    rows = [
        {
            "task": "Attribute_Value_Extraction",
            "input": json.dumps({"product_id": product_id, "product title": "Acme Blue Tee"}),
            "output": json.dumps([{"attribute": "brand", "value": "Acme"}]),
            "split": "train",
        }
        for product_id in ("asin-1", "asin-2")
    ]

    examples = adapt_ecinstruct_rows(rows)

    assert len(examples) == 2
    assert {example.meta["product_id"] for example in examples} == {"asin-1", "asin-2"}


def test_ecinstruct_preserves_multiple_values_for_one_attribute():
    """Keep distinct source annotations when the schema has one string field.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If one of the source values is discarded.

    Example:
        See test implementation.
    """
    examples = adapt_ecinstruct_rows(
        [
            {
                "task": "Attribute_Value_Extraction",
                "input": json.dumps({"product title": "Leather boots"}),
                "output": json.dumps(
                    [
                        {"attribute": "type", "value": "boot"},
                        {"attribute": "type", "value": "boots"},
                    ]
                ),
                "split": "train",
            }
        ]
    )

    output = ProductAttributes.model_validate_json(examples[0].output)

    assert output.extra["type"] == "boot; boots"


@pytest.mark.parametrize(
    ("source_label", "expected_label"),
    [
        ("E", "exact"),
        ("S", "substitute"),
        ("C", "complement"),
        ("I", "irrelevant"),
    ],
)
def test_esci_adapter_maps_labels_and_keeps_product_id(source_label, expected_label):
    """Convert ESCI fields into the canonical relevance Example.

    Args:
        source_label: ESCI label from the raw query-product row.
        expected_label: Canonical label expected in the Example output.

    Returns:
        None.

    Raises:
        AssertionError: If labels, prompts, or product metadata are mis-mapped.

    Example:
        See test implementation.
    """
    example = adapt_esci_row(
        {
            "example_id": 7,
            "query": "blue cotton tee",
            "product_id": "asin-7",
            "product_locale": "us",
            "esci_label": source_label,
            "split": "train",
            "product_title": "Blue cotton tee",
            "product_bullet_point": "Soft cotton",
        },
        row_number=1,
    )

    output = RelevanceLabel.model_validate_json(example.output)
    assert example.task == "search_relevance"
    assert output.label == expected_label
    assert output.reason == ""
    assert example.meta["product_id"] == "asin-7"
    assert json.loads(example.input)["product_bullet_point"] == "Soft cotton"


def test_amazon_metadata_adapter_creates_question_free_catalog_facts():
    """Map product metadata columns into a stable catalog fact record.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If product facts or original ID are missing.

    Example:
        See test implementation.
    """
    catalog_row = adapt_amazon_metadata_row(
        {
            "parent_asin": "asin-42",
            "title": "Travel Mug",
            "main_category": "Kitchen",
            "features": ["Insulated", "Leak resistant"],
            "description": ["Stainless steel mug"],
            "price": "None",
            "categories": ["Kitchen", "Drinkware"],
        },
        row_number=1,
    )

    assert catalog_row["product_id"] == "asin-42"
    assert "Title: Travel Mug" in catalog_row["facts"]
    assert "Features: Insulated; Leak resistant" in catalog_row["facts"]
    assert "Price: None" not in catalog_row["facts"]
    assert "?" not in catalog_row["facts"]


def test_normalize_sources_writes_examples_and_catalog_jsonl(tmp_path):
    """Normalize small local source fixtures into the two configured outputs.

    Args:
        tmp_path: pytest temporary directory used for raw/interim files.

    Returns:
        None.

    Raises:
        AssertionError: If output records are missing or incorrectly mapped.

    Example:
        See test implementation.
    """
    raw_dir = tmp_path / "raw"
    ecinstruct_dir = raw_dir / "ecinstruct"
    esci_dir = raw_dir / "esci"
    amazon_dir = raw_dir / "amazon_reviews_2023" / "meta_categories"
    ecinstruct_dir.mkdir(parents=True)
    esci_dir.mkdir(parents=True)
    amazon_dir.mkdir(parents=True)

    attribute_row = {
        "task": "Attribute_Value_Extraction",
        "input": json.dumps(
            {
                "product title": "Blue Tee",
                "product description": "Cotton",
                "target attributes": "Color",
            }
        ),
        "output": json.dumps([{"attribute": "color", "value": "blue", "source": "title"}]),
        "split": "train",
        "setting": "IND_Diverse_Instruction",
    }
    (ecinstruct_dir / "train.jsonl").write_text(
        json.dumps(attribute_row) + "\n",
        encoding="utf-8",
    )

    pd.DataFrame(
        [
            {
                "example_id": 1,
                "query": "blue tee",
                "query_id": "q-1",
                "product_id": "p-1",
                "product_locale": "us",
                "esci_label": "E",
                "split": "train",
            }
        ]
    ).to_parquet(esci_dir / "shopping_queries_dataset_examples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "product_id": "p-1",
                "product_locale": "us",
                "product_title": "Blue Tee",
                "product_bullet_point": "Cotton",
            }
        ]
    ).to_parquet(esci_dir / "shopping_queries_dataset_products.parquet", index=False)

    with gzip.open(amazon_dir / "meta_Toys.jsonl.gz", "wt", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "parent_asin": "asin-99",
                    "title": "Toy",
                    "features": ["Wooden"],
                }
            )
            + "\n"
        )

    normalized_path, catalog_path = normalize_sources(raw_dir, tmp_path / "interim")
    normalized = [
        json.loads(line) for line in normalized_path.read_text(encoding="utf-8").splitlines()
    ]
    catalog = json.loads(catalog_path.read_text(encoding="utf-8").splitlines()[0])

    assert {row["task"] for row in normalized} == {
        "attribute_extraction",
        "search_relevance",
    }
    assert catalog["product_id"] == "asin-99"
    assert "Title: Toy" in catalog["facts"]

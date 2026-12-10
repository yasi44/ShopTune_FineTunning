"""Tests for validated ShopTune JSONL serialization.

Inputs:
    Example records and temporary JSONL files.

Outputs:
    Assertions verifying round-trip behavior and validation failures.
"""

import json

import pytest

from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example


def test_jsonl_read_write_round_trip(tmp_path):
    """Write and read records while preserving their values and order.

    Args:
        tmp_path: pytest temporary directory for the JSONL fixture.

    Returns:
        None.

    Raises:
        AssertionError: If serialization changes a record.

    Example:
        See test implementation.
    """
    records = [
        Example(
            id="item-1",
            task="grounded_qa",
            system="Use facts only.",
            input="What color?",
            output="Blue.",
            source="catalog",
            split="test",
            meta={"product_id": "p-1", "tags": ["shirt", "blue"]},
        )
    ]
    path = tmp_path / "examples.jsonl"

    write_jsonl(path, records)

    assert read_jsonl(path) == records


def test_read_jsonl_rejects_invalid_record_with_line_number(tmp_path):
    """Include the file and row number when a JSON row fails schema validation.

    Args:
        tmp_path: pytest temporary directory for the invalid JSONL fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an invalid record is accepted or lacks line context.

    Example:
        See test implementation.
    """
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "item-1",
                "task": "unknown",
                "system": "Prompt",
                "input": "Input",
                "output": "Output",
                "source": "catalog",
                "split": "train",
                "meta": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"invalid\.jsonl:1: row does not match Example"):
        read_jsonl(path)


def test_write_jsonl_validates_all_rows_before_creating_file(tmp_path):
    """Do not leave a partial destination when any supplied row is invalid.

    Args:
        tmp_path: pytest temporary directory for the destination.

    Returns:
        None.

    Raises:
        AssertionError: If invalid input is accepted or creates a file.

    Example:
        See test implementation.
    """
    path = tmp_path / "invalid.jsonl"
    valid = Example(
        id="item-1",
        task="grounded_qa",
        system="Use facts only.",
        input="Question",
        output="Answer",
        source="catalog",
        split="train",
        meta={},
    )
    invalid = valid.model_dump()
    invalid["task"] = "unknown"

    with pytest.raises(ValueError, match="row 2 does not match Example"):
        write_jsonl(path, [valid, invalid])

    assert not path.exists()

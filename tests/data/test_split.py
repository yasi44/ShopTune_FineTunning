"""Tests for product-group dataset splitting and frozen test data.

Inputs:
    Hand-written examples with task labels and product IDs.

Outputs:
    Assertions verifying split integrity, determinism, and SHA256 protection.
"""

import hashlib
from pathlib import Path

import pytest

from shoptune.data.schemas import Example, Task
from shoptune.data.split import split_examples, verify_frozen_test


def _example(
    example_id: str,
    task: Task,
    product_id: str | None,
    input_text: str,
) -> Example:
    """Create an Example with an optional product ID for split tests.

    Args:
        example_id: Stable example identifier.
        task: ShopTune task represented by this row.
        product_id: Optional product group identifier.
        input_text: Unique task input text.

    Returns:
        A validated Example model.

    Raises:
        pydantic.ValidationError: If base Example fields are invalid.

    Example:
        >>> row = _example("id-1", "search_relevance", "p-1", "Unique text.")
    """
    return Example(
        id=example_id,
        task=task,
        system="Test system.",
        input=input_text,
        output='{"label":"exact","reason":"Matches."}',
        source="test",
        split="normalized",
        meta={"product_id": product_id},
    )


def test_split_examples_keeps_product_groups_together_and_is_deterministic() -> None:
    """Keep cross-task product rows together and repeat the same seeded split.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If group integrity, split labels, or determinism fails.

    Example:
        See test implementation.
    """
    tasks: tuple[Task, Task] = ("attribute_extraction", "search_relevance")
    examples = [
        _example(
            f"{task}-{product_number}",
            task,
            f"product-{product_number}",
            f"Distinct product {product_number} task {task} details.",
        )
        for product_number in range(30)
        for task in tasks
    ]

    first = split_examples(examples, train_size=8, val_size=1, test_size=1, seed=42)
    second = split_examples(examples, train_size=8, val_size=1, test_size=1, seed=42)

    product_splits: dict[str, set[str]] = {}
    for split_name, rows in first.items():
        for row in rows:
            assert row.split == split_name
            product_id = str(row.meta["product_id"])
            product_splits.setdefault(product_id, set()).add(split_name)
    assert all(len(splits) == 1 for splits in product_splits.values())
    assert {split_name: [row.id for row in rows] for split_name, rows in first.items()} == {
        split_name: [row.id for row in rows] for split_name, rows in second.items()
    }
    assert all(first[split_name] for split_name in ("train", "val", "test"))
    assert all(
        {row.task for row in first[split_name]} == set(tasks)
        for split_name in ("train", "val", "test")
    )
    expected_product_counts = {"train": 24, "val": 3, "test": 3}
    assert {
        split_name: len({row.meta["product_id"] for row in rows})
        for split_name, rows in first.items()
    } == expected_product_counts


def test_split_keeps_task_c_with_same_product_group() -> None:
    examples = [
        example
        for product_number in range(1, 7)
        for example in (
            _example(
                f"a-{product_number}",
                "attribute_extraction",
                f"P-{product_number}",
                f"Attribute details {product_number}",
            ),
            _example(
                f"c-{product_number}",
                "grounded_qa",
                f"P-{product_number}",
                f"Question plus fact block {product_number}",
            ),
        )
    ]

    splits = split_examples(
        examples,
        train_size=4,
        val_size=1,
        test_size=1,
        seed=42,
    )

    p1_locations = [
        split_name
        for split_name, rows in splits.items()
        if any(example.meta["product_id"] == "P-1" for example in rows)
    ]
    assert len(p1_locations) == 1
    p1_tasks = {
        example.task for example in splits[p1_locations[0]] if example.meta["product_id"] == "P-1"
    }
    assert p1_tasks == {"attribute_extraction", "grounded_qa"}


def test_verify_frozen_test_rejects_a_modified_test_file(tmp_path: Path) -> None:
    """Detect any change to the bytes of a frozen test JSONL file.

    Args:
        tmp_path: Temporary directory used for the test file and digest.

    Returns:
        None.

    Raises:
        AssertionError: If the digest is not verified or a changed file passes.

    Example:
        See test implementation.
    """
    test_path = tmp_path / "test.jsonl"
    hash_path = tmp_path / "test.sha256"
    test_path.write_text('{"id":"test-1"}\n', encoding="utf-8")
    digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
    hash_path.write_text(digest + "\n", encoding="utf-8")

    assert verify_frozen_test(test_path, hash_path) == digest

    test_path.write_text('{"id":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen test set changed"):
        verify_frozen_test(test_path, hash_path)

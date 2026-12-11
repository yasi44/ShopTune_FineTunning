"""Tests for exact/near deduplication and split leakage checks.

Inputs:
    Small hand-written Examples with duplicates and product IDs.

Outputs:
    Assertions verifying removed rows, similarity decisions, and leakage reports.
"""

import json
from pathlib import Path

import pytest

from shoptune.data import dedup as dedup_module
from shoptune.data.dedup import check_leakage, deduplicate_file, exact_dedup, near_dedup
from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example


def _example(
    example_id: str,
    input_text: str,
    output: str = '{"label":"exact","reason":"Matches."}',
    product_id: str | None = None,
) -> Example:
    """Create a relevance Example for deduplication tests.

    Args:
        example_id: Stable example identifier.
        input_text: Example input text.
        output: Serialized response.
        product_id: Optional metadata product ID.

    Returns:
        A validated Example model.

    Raises:
        pydantic.ValidationError: If base Example fields are invalid.

    Example:
        >>> row = _example("train-1", "Blue cotton tee")
    """
    return Example(
        id=example_id,
        task="search_relevance",
        system="Grade relevance.",
        input=input_text,
        output=output,
        source="test",
        split="train",
        meta={"product_id": product_id},
    )


def test_exact_dedup_hashes_canonicalized_input_and_output():
    """Remove rows equal after unicode, whitespace, and JSON-key normalization.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the duplicate is retained or the wrong row is kept.

    Example:
        See test implementation.
    """
    first = _example(
        "first",
        '{"b":" Ｔee  ","a":1}',
        output='{"reason":"Matches.","label":"exact"}',
    )
    duplicate = _example(
        "duplicate",
        '{"a":1,"b":"Tee"}',
        output='{"label":"exact","reason":"Matches."}',
    )

    kept, removed = exact_dedup([first, duplicate])

    assert [example.id for example in kept] == ["first"]
    assert removed == 1


def test_near_dedup_removes_texts_that_differ_by_one_word():
    """Use MinHash LSH to find a high-Jaccard one-word variation.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the near-duplicate row remains.

    Example:
        See test implementation.
    """
    original = (
        "blue cotton tee with long sleeves and a crew neck made for comfortable everyday wear"
    )
    changed = original.replace("comfortable", "lightweight")

    kept, removed = near_dedup(
        [_example("first", original), _example("near", changed)],
        threshold=0.85,
    )

    assert [example.id for example in kept] == ["first"]
    assert removed == 1


def test_check_leakage_reports_overlapping_product_id_and_near_duplicate_text():
    """Catch the same product and similar text crossing train/test boundaries.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If either leakage type is absent from the report.

    Example:
        See test implementation.
    """
    original = (
        "blue cotton tee with long sleeves and a crew neck made for comfortable everyday wear"
    )
    changed = original.replace("comfortable", "lightweight")
    train = [_example("train-1", original, product_id="ASIN-42")]
    test = [_example("test-1", changed, product_id="asin-42")]

    report = check_leakage(train, test, threshold=0.85)

    assert report["has_leakage"] is True
    assert report["overlapping_product_ids"] == ["asin-42"]
    assert report["near_duplicate_pairs"] == [
        {
            "train_id": "train-1",
            "test_id": "test-1",
            "jaccard_similarity": 0.9,
        }
    ]


def test_deduplicate_file_writes_rows_and_duplicate_report(tmp_path):
    """Run both dedup passes and persist their counts.

    Args:
        tmp_path: Temporary directory used for input and output files.

    Returns:
        None.

    Raises:
        AssertionError: If output rows or report counts are incorrect.

    Example:
        See test implementation.
    """
    input_path = tmp_path / "cleaned.jsonl"
    output_path = tmp_path / "deduped.jsonl"
    report_path = tmp_path / "reports" / "dedup_report.json"
    text = "blue cotton tee with long sleeves and a crew neck made for comfortable everyday wear"
    write_jsonl(
        input_path,
        [
            _example("first", text),
            _example("exact", text),
            _example("near", text.replace("comfortable", "lightweight")),
        ],
    )

    report = deduplicate_file(
        input_path,
        output_path,
        report_path,
        threshold=0.85,
    )

    assert [example.id for example in read_jsonl(output_path)] == ["first"]
    assert report["exact_duplicates_removed"] == 1
    assert report["near_duplicates_removed"] == 1
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_deduplicate_cli_accepts_pii_scrubbed_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Allow the DVC pipeline to deduplicate PII-scrubbed examples.

    Args:
        monkeypatch: pytest fixture replacing the file-processing function.
        tmp_path: Temporary directory used for the scrubbed input path.

    Returns:
        None.

    Raises:
        AssertionError: If the input override is ignored.

    Example:
        See test implementation.
    """
    scrubbed_input = tmp_path / "pii_scrubbed.jsonl"
    captured_paths: list[Path] = []

    def fake_deduplicate_file(
        input_path: Path,
        output_path: Path,
        report_path: Path,
        threshold: float,
    ) -> dict[str, int | float]:
        del output_path, report_path, threshold
        captured_paths.append(input_path)
        return {"input_rows": 0}

    monkeypatch.setattr(dedup_module, "deduplicate_file", fake_deduplicate_file)
    dedup_module.deduplicate(input_path=scrubbed_input)

    assert captured_paths == [scrubbed_input]

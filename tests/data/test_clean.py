"""Tests for normalized data cleaning.

Inputs:
    Hand-written Examples containing markup, invalid outputs, and bad labels.

Outputs:
    Assertions for text normalization, drop reasons, and report files.
"""

import json

import pytest

from shoptune.data.clean import clean_examples, clean_file
from shoptune.data.io import write_jsonl
from shoptune.data.schemas import Example, Task


def _example(
    task: Task = "attribute_extraction",
    input_text: str = "Brand: Acme",
    output: str | None = None,
) -> Example:
    """Create a small valid Example for cleaner tests.

    Args:
        task: Task name to assign to the Example.
        input_text: Input content.
        output: Optional output JSON; defaults to a valid Task A response.

    Returns:
        A validated Example model.

    Raises:
        pydantic.ValidationError: If the provided task is not supported.

    Example:
        >>> _example().task
        'attribute_extraction'
    """
    if output is None:
        if task == "search_relevance":
            output = json.dumps({"label": "exact", "reason": "Matches the query."})
        else:
            output = json.dumps(
                {
                    "brand": "Acme",
                    "color": None,
                    "material": None,
                    "size": None,
                    "category": None,
                    "extra": {},
                }
            )
    return Example(
        id="item-1",
        task=task,
        system="<b>Extract product information.</b>",
        input=input_text,
        output=output,
        source="test",
        split="train",
        meta={"product_id": "p-1"},
    )


def _clean(
    examples: list[Example],
    max_input_chars: int = 100,
) -> tuple[list[Example], dict[str, int]]:
    """Run the cleaner with short test limits.

    Args:
        examples: Examples to clean.
        max_input_chars: Maximum input length to allow.

    Returns:
        Kept rows and drop counts.

    Raises:
        ValueError: If a test limit is invalid.

    Example:
        >>> kept, counts = _clean([_example()])
    """
    return clean_examples(
        examples,
        max_system_chars=100,
        max_input_chars=max_input_chars,
        max_output_chars=1000,
    )


def test_clean_examples_removes_html_and_normalizes_unicode_and_whitespace():
    """Normalize markup, compatibility unicode, and repeated whitespace.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a text field was not normalized.

    Example:
        See test implementation.
    """
    row = _example(
        input_text=json.dumps({"product title": "<p>Brand:  Ａcme<br> Tee</p>"}),
        output=json.dumps(
            {
                "brand": "Acme",
                "color": None,
                "material": None,
                "size": None,
                "category": None,
                "extra": {},
            }
        ),
    )

    cleaned, dropped = _clean([row])

    assert len(cleaned) == 1
    assert cleaned[0].system == "Extract product information."
    assert json.loads(cleaned[0].input)["product title"] == "Brand: Acme Tee"
    assert dropped == {
        "empty": 0,
        "too_long": 0,
        "invalid_task_output": 0,
        "hallucinated_value": 0,
    }


def test_clean_examples_drops_empty_rows():
    """Drop a row whose input becomes empty after markup removal.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the empty row is retained or miscounted.

    Example:
        See test implementation.
    """
    cleaned, dropped = _clean([_example(input_text="<p>  </p>")])

    assert cleaned == []
    assert dropped["empty"] == 1


def test_clean_examples_drops_rows_over_configured_length():
    """Drop an input longer than its configured character limit.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the overlength row is retained or miscounted.

    Example:
        See test implementation.
    """
    cleaned, dropped = _clean([_example(input_text="Brand: Acme")], max_input_chars=5)

    assert cleaned == []
    assert dropped["too_long"] == 1


@pytest.mark.parametrize(
    ("task", "output"),
    [
        ("attribute_extraction", '{"brand":"Acme"}'),
        ("search_relevance", '{"label":"not-a-label","reason":"Invalid label."}'),
    ],
)
def test_clean_examples_drops_invalid_task_outputs(task: Task, output: str):
    """Drop Task A/B responses that fail their Pydantic output schemas.

    Args:
        task: Task associated with the invalid response.
        output: Invalid JSON response for that task.

    Returns:
        None.

    Raises:
        AssertionError: If invalid output is retained or miscounted.

    Example:
        See test implementation.
    """
    cleaned, dropped = _clean([_example(task=task, output=output)])

    assert cleaned == []
    assert dropped["invalid_task_output"] == 1


def test_clean_examples_drops_task_a_values_not_found_in_input():
    """Drop an attribute value that is not grounded in its input text.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If the hallucinated value is retained or miscounted.

    Example:
        See test implementation.
    """
    cleaned, dropped = _clean([_example(input_text="Brand: Other")])

    assert cleaned == []
    assert dropped["hallucinated_value"] == 1


def test_clean_examples_checks_grounding_against_decoded_json_input():
    """Do not reject text values merely because JSON escapes quote characters.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a value present in decoded input is dropped.

    Example:
        See test implementation.
    """
    row = _example(
        input_text=json.dumps({"product title": '42" stainless steel hood'}),
        output=json.dumps(
            {
                "brand": None,
                "color": None,
                "material": None,
                "size": None,
                "category": None,
                "extra": {"width": '42"'},
            }
        ),
    )

    cleaned, dropped = _clean([row])

    assert len(cleaned) == 1
    assert dropped["hallucinated_value"] == 0


def test_clean_file_writes_cleaned_jsonl_and_drop_report(tmp_path):
    """Write kept rows and per-reason counts to their configured paths.

    Args:
        tmp_path: Pytest temporary directory for input and output files.

    Returns:
        None.

    Raises:
        AssertionError: If output records or drop counts are incorrect.

    Example:
        See test implementation.
    """
    input_path = tmp_path / "normalized.jsonl"
    output_path = tmp_path / "cleaned.jsonl"
    report_path = tmp_path / "reports" / "clean_report.json"
    write_jsonl(
        input_path,
        [
            _example(),
            _example(input_text="<p> </p>"),
        ],
    )

    report = clean_file(
        input_path,
        output_path,
        report_path,
        max_system_chars=100,
        max_input_chars=100,
        max_output_chars=1000,
    )

    assert report["input_rows"] == 2
    assert report["kept_rows"] == 1
    assert report["dropped_rows"] == 1
    assert report["dropped_by_reason"]["empty"] == 1
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

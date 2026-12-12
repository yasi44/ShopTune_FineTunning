"""Tests for error categorization and Markdown report generation."""

import json
from pathlib import Path

import pytest

from shoptune.data.schemas import Task
from shoptune.eval.errors import categorize_prediction, write_error_reports

TASK_A_GOLD = (
    '{"brand":"Acme","color":"red","material":null,"size":null,"category":"shirt","extra":{}}'
)
TASK_B_GOLD = '{"label":"exact","reason":"Matches the query."}'


@pytest.mark.parametrize(
    ("task", "input_text", "gold_output", "raw_prediction", "expected_category"),
    [
        ("attribute_extraction", "Acme red shirt", TASK_A_GOLD, "not json", "invalid JSON"),
        (
            "attribute_extraction",
            "Acme red shirt",
            TASK_A_GOLD,
            '{"brand":"Acme"}',
            "wrong schema",
        ),
        (
            "attribute_extraction",
            "Acme red shirt",
            TASK_A_GOLD,
            '{"brand":"Acme","color":"blue","material":null,"size":null,'
            '"category":"shirt","extra":{}}',
            "hallucinated value",
        ),
        (
            "attribute_extraction",
            "Acme red shirt",
            TASK_A_GOLD,
            '{"brand":"Acme","color":null,"material":null,"size":null,'
            '"category":"shirt","extra":{}}',
            "missed attribute",
        ),
        (
            "search_relevance",
            "red shirt search",
            TASK_B_GOLD,
            '{"label":"irrelevant","reason":"Does not match."}',
            "wrong label",
        ),
        (
            "search_relevance",
            "red shirt search",
            TASK_B_GOLD,
            '{"label":"substitute","reason":"Similar product."}',
            "confused neighbouring label",
        ),
    ],
)
def test_categorize_prediction(
    task: Task,
    input_text: str,
    gold_output: str,
    raw_prediction: str,
    expected_category: str,
) -> None:
    assert categorize_prediction(task, input_text, gold_output, raw_prediction) == expected_category


def test_categorize_prediction_returns_none_for_correct_output() -> None:
    assert (
        categorize_prediction(
            "search_relevance",
            "red shirt search",
            TASK_B_GOLD,
            TASK_B_GOLD,
        )
        is None
    )


def test_write_error_reports_summarizes_and_limits_examples(tmp_path: Path) -> None:
    predictions_path = tmp_path / "predictions.jsonl"
    records = [
        {
            "id": "bad-attribute",
            "task": "attribute_extraction",
            "input": "Acme red shirt",
            "gold_output": TASK_A_GOLD,
            "raw_prediction": "not json",
        },
        {
            "id": "bad-label",
            "task": "search_relevance",
            "input": "red shirt search",
            "gold_output": TASK_B_GOLD,
            "raw_prediction": '{"label":"substitute","reason":"Similar."}',
        },
        {
            "id": "qa-row",
            "task": "grounded_qa",
            "input": "Question",
            "gold_output": "Gold answer",
            "raw_prediction": "Model answer",
        },
    ]
    predictions_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    reports = write_error_reports(predictions_path, tmp_path / "errors", top_n=1)

    attribute_report = reports["attribute_extraction"].read_text(encoding="utf-8")
    relevance_report = reports["search_relevance"].read_text(encoding="utf-8")
    qa_report = reports["grounded_qa"].read_text(encoding="utf-8")
    assert set(reports) == {"attribute_extraction", "search_relevance", "grounded_qa"}
    assert "| invalid JSON | 1 | 1 |" in attribute_report
    assert "bad-attribute" in attribute_report
    assert "**Input**" in attribute_report
    assert "**Gold output**" in attribute_report
    assert "**Prediction**" in attribute_report
    assert "confused neighbouring label" in relevance_report
    assert "No QA error categories are defined" in qa_report
    assert all(path.is_file() for path in reports.values())

"""Create ranked, human-readable error reports from evaluation predictions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from shoptune.data.schemas import ProductAttributes, RelevanceLabel, Task
from shoptune.eval.parsing import (
    extract_json_objects,
    parse_product_attributes,
    parse_relevance_label,
)
from shoptune.utils.logging import get_logger

ErrorCategory = Literal[
    "invalid JSON",
    "wrong schema",
    "hallucinated value",
    "missed attribute",
    "wrong label",
    "confused neighbouring label",
]

TASK_CATEGORIES: dict[Task, tuple[ErrorCategory, ...]] = {
    "attribute_extraction": (
        "invalid JSON",
        "wrong schema",
        "hallucinated value",
        "missed attribute",
    ),
    "search_relevance": (
        "invalid JSON",
        "wrong schema",
        "wrong label",
        "confused neighbouring label",
    ),
    "grounded_qa": (),
}

CATEGORY_SEVERITY: dict[ErrorCategory, int] = {
    "invalid JSON": 6,
    "wrong schema": 5,
    "hallucinated value": 4,
    "wrong label": 3,
    "confused neighbouring label": 2,
    "missed attribute": 1,
}
LABEL_ORDER = ("exact", "substitute", "complement", "irrelevant")


@dataclass(frozen=True)
class ErrorExample:
    """Keep a prediction and its primary category together for ranking."""

    example_id: str
    task: Task
    input_text: str
    gold_output: str
    raw_prediction: str
    category: ErrorCategory
    mismatch_count: int


def _attribute_values(attributes: ProductAttributes) -> dict[str, str | None]:
    values: dict[str, str | None] = {
        name: getattr(attributes, name)
        for name in ("brand", "color", "material", "size", "category")
    }
    values.update({f"extra.{name}": value for name, value in attributes.extra.items()})
    return values


def _parse_failure_category(raw_prediction: str, parse_error: str | None) -> ErrorCategory | None:
    if parse_error is None:
        return None
    candidates, _ = extract_json_objects(raw_prediction)
    return "wrong schema" if candidates else "invalid JSON"


def categorize_prediction(
    task: Task,
    input_text: str,
    gold_output: str,
    raw_prediction: str,
) -> ErrorCategory | None:
    """Return the primary error category, or ``None`` for a correct prediction."""
    if task == "attribute_extraction":
        try:
            gold_attributes = ProductAttributes.model_validate_json(gold_output)
        except ValidationError as exc:
            raise ValueError("Gold output is not valid ProductAttributes JSON") from exc

        predicted_attributes, parse_error = parse_product_attributes(raw_prediction)
        parse_category = _parse_failure_category(raw_prediction, parse_error)
        if parse_category is not None:
            return parse_category
        if predicted_attributes is None:
            raise RuntimeError("Product-attribute parser returned no result without an error")

        gold_values = _attribute_values(gold_attributes)
        predicted_values = _attribute_values(predicted_attributes)
        value_mismatches = sum(
            gold_values.get(name) != predicted_values.get(name)
            for name in gold_values.keys() | predicted_values.keys()
        )
        has_hallucinated_value = any(
            value is not None
            and (not value.strip() or value.casefold() not in input_text.casefold())
            for value in predicted_values.values()
        )
        if has_hallucinated_value:
            return "hallucinated value"
        if value_mismatches:
            return "missed attribute"
        return None

    if task == "search_relevance":
        try:
            gold_relevance = RelevanceLabel.model_validate_json(gold_output)
        except ValidationError as exc:
            raise ValueError("Gold output is not a valid RelevanceLabel JSON") from exc

        predicted_relevance, parse_error = parse_relevance_label(raw_prediction)
        parse_category = _parse_failure_category(raw_prediction, parse_error)
        if parse_category is not None:
            return parse_category
        if predicted_relevance is None:
            raise RuntimeError("Relevance parser returned no result without an error")
        if predicted_relevance.label == gold_relevance.label:
            return None
        label_distance = abs(
            LABEL_ORDER.index(predicted_relevance.label) - LABEL_ORDER.index(gold_relevance.label)
        )
        return "confused neighbouring label" if label_distance == 1 else "wrong label"

    raise ValueError(f"Error categorization is not defined for task {task!r}")


def _required_string(record: Mapping[str, object], key: str, line_number: int) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Prediction JSONL line {line_number} must contain string field {key!r}")
    return value


def _read_error_examples(predictions_path: Path) -> tuple[list[ErrorExample], int]:
    errors: list[ErrorExample] = []
    skipped_qa = 0
    for line_number, line in enumerate(
        predictions_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {predictions_path} at line {line_number}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Prediction JSONL line {line_number} must be a JSON object")

        task_value = record.get("task")
        if not isinstance(task_value, str) or task_value not in TASK_CATEGORIES:
            raise ValueError(
                f"Prediction JSONL line {line_number} has unsupported task {task_value!r}"
            )
        task: Task = task_value
        if task == "grounded_qa":
            skipped_qa += 1
            continue

        example_id = _required_string(record, "id", line_number)
        input_text = _required_string(record, "input", line_number)
        gold_output = _required_string(record, "gold_output", line_number)
        raw_prediction = _required_string(record, "raw_prediction", line_number)
        category = categorize_prediction(task, input_text, gold_output, raw_prediction)
        if category is None:
            continue

        mismatch_count = 1
        if task == "attribute_extraction" and category in {
            "hallucinated value",
            "missed attribute",
        }:
            gold = ProductAttributes.model_validate_json(gold_output)
            predicted, _ = parse_product_attributes(raw_prediction)
            if predicted is not None:
                gold_values = _attribute_values(gold)
                predicted_values = _attribute_values(predicted)
                mismatch_count = sum(
                    gold_values.get(name) != predicted_values.get(name)
                    for name in gold_values.keys() | predicted_values.keys()
                )
                mismatch_count = max(mismatch_count, 1)

        errors.append(
            ErrorExample(
                example_id=example_id,
                task=task,
                input_text=input_text,
                gold_output=gold_output,
                raw_prediction=raw_prediction,
                category=category,
                mismatch_count=mismatch_count,
            )
        )
    return errors, skipped_qa


def _markdown_code_block(value: str) -> str:
    fence_length = max(3, max((len(run) for run in re.findall(r"`+", value)), default=0) + 1)
    fence = "`" * fence_length
    return f"{fence}text\n{value or '(empty)'}\n{fence}"


def _render_task_report(
    task: Task,
    errors: list[ErrorExample],
    top_n: int,
    skipped_qa: int,
) -> str:
    category_counts = Counter(example.category for example in errors if example.task == task)
    ranked = sorted(
        (example for example in errors if example.task == task),
        key=lambda example: (
            -CATEGORY_SEVERITY[example.category],
            -example.mismatch_count,
            example.example_id,
        ),
    )
    selected = ranked[:top_n]
    lines = [
        f"# Error analysis: `{task}`",
        "",
        f"Showing {len(selected)} of {len(ranked)} errors (maximum {top_n}).",
        "Ranked by category severity, then attribute-mismatch count, with ID as the tie-breaker.",
        "",
        "## Category summary",
        "",
        "| Category | Total errors | Shown |",
        "|---|---:|---:|",
    ]
    for category in TASK_CATEGORIES[task]:
        shown_count = sum(example.category == category for example in selected)
        lines.append(f"| {category} | {category_counts[category]} | {shown_count} |")

    if task == "grounded_qa":
        lines.extend(
            [
                "",
                "No QA error categories are defined in this step.",
                f"Skipped {skipped_qa} grounded-QA prediction(s).",
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(["", "## Ranked examples", ""])
    if not selected:
        lines.append("No errors found.")
    for rank, example in enumerate(selected, start=1):
        lines.extend(
            [
                f"### {rank}. `{example.example_id}` — {example.category}",
                "",
                "**Input**",
                "",
                _markdown_code_block(example.input_text),
                "",
                "**Gold output**",
                "",
                _markdown_code_block(example.gold_output),
                "",
                "**Prediction**",
                "",
                _markdown_code_block(example.raw_prediction),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_error_reports(
    predictions_path: str | Path,
    output_dir: str | Path,
    *,
    top_n: int = 50,
) -> dict[Task, Path]:
    """Write per-task Markdown reports ordered by error severity and mismatch count."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")

    prediction_file = Path(predictions_path)
    errors, skipped_qa = _read_error_examples(prediction_file)
    logger = get_logger(__name__)
    if skipped_qa:
        logger.info(
            "error_analysis_task_skipped",
            task="grounded_qa",
            reason="no_grounded_qa_error_categories_defined",
            skipped_examples=skipped_qa,
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    reports: dict[Task, Path] = {}
    for task in TASK_CATEGORIES:
        report_path = destination / f"{task}.md"
        report_path.write_text(
            _render_task_report(task, errors, top_n, skipped_qa),
            encoding="utf-8",
        )
        reports[task] = report_path
    return reports


def _model_directory_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._-") or "model"


def main() -> None:
    """Generate error reports for an evaluation run selected by model name."""
    parser = argparse.ArgumentParser(description="Generate ranked evaluation error reports.")
    parser.add_argument("--model", required=True, help="Model name used for the evaluation run.")
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Prediction JSONL path; defaults to reports/runs/<model>/predictions.jsonl.",
    )
    parser.add_argument("--top-n", type=int, default=50, help="Maximum examples per task.")
    arguments = parser.parse_args()

    model_directory = _model_directory_name(arguments.model)
    predictions_path = arguments.predictions or (
        Path("reports") / "runs" / model_directory / "predictions.jsonl"
    )
    output_dir = Path("reports") / "errors" / model_directory
    paths = write_error_reports(predictions_path, output_dir, top_n=arguments.top_n)
    for task, path in paths.items():
        print(f"{task}: {path}")


if __name__ == "__main__":
    main()

"""Create a test-set hallucination and error-case report for SFT versus DPO."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

from shoptune.data.schemas import ProductAttributes
from shoptune.eval.compare import _latest_run, _read_prediction_rows, _unique_by_id
from shoptune.eval.metrics_qa import REFUSAL_TEXT, NLIEntailmentScorer


class FaithfulnessScorer(Protocol):
    """Score answer entailment against product facts."""

    def score(self, product_facts: Sequence[str], answers: Sequence[str]) -> list[float]:
        """Return one entailment probability for each answer."""


def _product_id(row: Mapping[str, Any]) -> str | None:
    meta = row.get("meta")
    product_id = meta.get("product_id") if isinstance(meta, Mapping) else None
    return product_id.strip() if isinstance(product_id, str) and product_id.strip() else None


def _category_from_meta(row: Mapping[str, Any]) -> str | None:
    meta = row.get("meta")
    if not isinstance(meta, Mapping):
        return None
    for key in ("product_category", "category", "main_category"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _category_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Resolve product categories from metadata, then Task A gold labels."""
    categories: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        product_id = _product_id(row)
        category = _category_from_meta(row)
        if product_id is not None and category is not None:
            categories[product_id].add(category)
        if row.get("task") != "attribute_extraction" or product_id is None:
            continue
        gold = row.get("gold_output")
        if not isinstance(gold, str):
            continue
        try:
            attributes = ProductAttributes.model_validate_json(gold)
        except ValueError:
            continue
        if attributes.category:
            categories[product_id].add(attributes.category.strip())
    return {
        product_id: (next(iter(values)) if len(values) == 1 else "Mixed / conflicting")
        for product_id, values in categories.items()
    }


def _question_and_facts(row: Mapping[str, Any]) -> tuple[str, str]:
    input_text = row.get("input")
    if not isinstance(input_text, str):
        raise ValueError("Task C prediction must include its input text")
    try:
        fields = json.loads(input_text)
    except json.JSONDecodeError:
        fields = None
    if isinstance(fields, dict):
        question = fields.get("question", fields.get("customer_question", ""))
        facts = fields.get("product_facts", fields.get("facts"))
        if isinstance(facts, str):
            fact_text = facts
        elif facts is not None:
            fact_text = json.dumps(facts, ensure_ascii=False, sort_keys=True)
        else:
            fact_text = ""
        return str(question), fact_text

    marker = "Product facts:"
    before, found, after = input_text.partition(marker)
    if found:
        question = before.partition("Question:")[2].strip()
        return question, after.strip()
    raise ValueError("Unable to extract product facts from a Task C prediction")


def _score_rows(
    rows: Sequence[Mapping[str, Any]],
    scorer: FaithfulnessScorer,
) -> dict[str, float]:
    answer_rows = [
        row
        for row in rows
        if row.get("task") == "grounded_qa"
        and isinstance(row.get("raw_prediction"), str)
        and row["raw_prediction"].strip() != REFUSAL_TEXT
    ]
    if not answer_rows:
        return {}
    facts = [_question_and_facts(row)[1] for row in answer_rows]
    answers = [str(row["raw_prediction"]) for row in answer_rows]
    scores = scorer.score(facts, answers)
    if len(scores) != len(answer_rows):
        raise ValueError("Faithfulness scorer returned a different number of scores than answers")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("Faithfulness scores must be finite probabilities in [0, 1]")
    return {
        str(row["id"]): float(score)
        for row, score in zip(answer_rows, scores, strict=True)
        if isinstance(row.get("id"), str)
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _model_metrics(
    rows: Sequence[Mapping[str, Any]],
    categories: Mapping[str, str],
    scores: Mapping[str, float],
    *,
    threshold: float,
) -> dict[str, Any]:
    qa_rows = [row for row in rows if row.get("task") == "grounded_qa"]
    unanswerable = [row for row in qa_rows if row.get("gold_output", "").strip() == REFUSAL_TEXT]
    answerable = [row for row in qa_rows if row.get("gold_output", "").strip() != REFUSAL_TEXT]
    correct_refusals = sum(
        row.get("raw_prediction", "").strip() == REFUSAL_TEXT for row in unanswerable
    )
    false_refusals = sum(
        row.get("raw_prediction", "").strip() == REFUSAL_TEXT for row in answerable
    )
    score_values = list(scores.values())

    category_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in qa_rows:
        example_id = row.get("id")
        if not isinstance(example_id, str) or example_id not in scores:
            continue
        product_id = _product_id(row)
        category = categories.get(product_id, "Unknown") if product_id else "Unknown"
        category_counts[category][0] += int(scores[example_id] < threshold)
        category_counts[category][1] += 1

    return {
        "faithfulness": mean(score_values) if score_values else None,
        "correct_refusal_rate": _rate(correct_refusals, len(unanswerable)),
        "false_refusal_rate": _rate(false_refusals, len(answerable)),
        "hallucination_by_category": {
            category: {
                "hallucination_rate": _rate(counts[0], counts[1]),
                "hallucinations": counts[0],
                "scored_answers": counts[1],
            }
            for category, counts in sorted(category_counts.items())
        },
    }


def _is_error(
    row: Mapping[str, Any],
    scores: Mapping[str, float],
    *,
    threshold: float,
) -> bool:
    prediction = row.get("raw_prediction", "")
    gold = row.get("gold_output", "")
    example_id = row.get("id")
    if not isinstance(prediction, str) or not isinstance(gold, str):
        return True
    refused = prediction.strip() == REFUSAL_TEXT
    if gold.strip() == REFUSAL_TEXT:
        return not refused
    if refused:
        return True
    return not isinstance(example_id, str) or scores.get(example_id, -math.inf) < threshold


def _short_text(value: Any, limit: int = 360) -> str:
    if not isinstance(value, str):
        return ""
    normalized = " ".join(value.split())
    return normalized if len(normalized) <= limit else normalized[: limit - 1] + "…"


def _markdown_cell(value: Any) -> str:
    return _short_text(value).replace("|", "\\|")


def _examples_table(
    title: str,
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    categories: Mapping[str, str],
) -> list[str]:
    lines = [
        f"### {title} ({len(pairs)})",
        "",
        "| ID / category | Question | Gold | SFT answer | DPO answer |",
        "| --- | --- | --- | --- | --- |",
    ]
    for sft_row, dpo_row in pairs:
        product_id = _product_id(sft_row)
        category = categories.get(product_id, "Unknown") if product_id else "Unknown"
        try:
            question, _ = _question_and_facts(sft_row)
        except ValueError:
            question = str(sft_row.get("input", ""))
        lines.append(
            "| "
            + " | ".join(
                (
                    _markdown_cell(f"{sft_row.get('id')} / {category}"),
                    _markdown_cell(question),
                    _markdown_cell(sft_row.get("gold_output")),
                    _markdown_cell(sft_row.get("raw_prediction")),
                    _markdown_cell(dpo_row.get("raw_prediction")),
                )
            )
            + " |"
        )
    if not pairs:
        lines.append("| No matching examples found | — | — | — | — |")
    lines.append("")
    return lines


def render_hallucination_report(
    sft_rows: Sequence[Mapping[str, Any]],
    dpo_rows: Sequence[Mapping[str, Any]],
    scorer: FaithfulnessScorer,
    *,
    threshold: float = 0.6,
) -> str:
    """Render metrics and paired QA examples from fake or saved prediction rows."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    sft_by_id = _unique_by_id(sft_rows)
    dpo_by_id = _unique_by_id(dpo_rows)
    sft_qa = {key: row for key, row in sft_by_id.items() if row.get("task") == "grounded_qa"}
    dpo_qa = {key: row for key, row in dpo_by_id.items() if row.get("task") == "grounded_qa"}
    if set(sft_qa) != set(dpo_qa):
        raise ValueError("SFT and DPO test predictions must contain the same Task C example IDs")

    sft_scores = _score_rows(list(sft_qa.values()), scorer)
    dpo_scores = _score_rows(list(dpo_qa.values()), scorer)
    categories = _category_map([*sft_rows, *dpo_rows])
    sft_metrics = _model_metrics(list(sft_qa.values()), categories, sft_scores, threshold=threshold)
    dpo_metrics = _model_metrics(list(dpo_qa.values()), categories, dpo_scores, threshold=threshold)

    fixed: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    worsened: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for example_id in sorted(sft_qa):
        sft_row, dpo_row = sft_qa[example_id], dpo_qa[example_id]
        sft_error = _is_error(sft_row, sft_scores, threshold=threshold)
        dpo_error = _is_error(dpo_row, dpo_scores, threshold=threshold)
        if sft_error and not dpo_error:
            fixed.append((sft_row, dpo_row))
        elif not sft_error and dpo_error:
            worsened.append((sft_row, dpo_row))

    def display_rate(value: float | None) -> str:
        return f"{value:.1%}" if value is not None else "n/a"

    lines = [
        "# Hallucination report: SFT vs DPO",
        "",
        f"Test split only. An answer is counted as hallucinated when its NLI faithfulness score "
        f"is below {threshold:.2f}; refusals are excluded from this rate.",
        "",
        "## Summary metrics",
        "",
        "| Model | Faithfulness (non-refusal answers) | Correct refusal rate | "
        "False-refusal rate |",
        "| --- | ---: | ---: | ---: |",
        "| SFT | "
        + " | ".join(
            (
                display_rate(sft_metrics["faithfulness"]),
                display_rate(sft_metrics["correct_refusal_rate"]),
                display_rate(sft_metrics["false_refusal_rate"]),
            )
        )
        + " |",
        "| DPO | "
        + " | ".join(
            (
                display_rate(dpo_metrics["faithfulness"]),
                display_rate(dpo_metrics["correct_refusal_rate"]),
                display_rate(dpo_metrics["false_refusal_rate"]),
            )
        )
        + " |",
        "",
        "## Hallucination rate by product category",
        "",
        "NLI scores below the threshold count as hallucinations. Refusals and rows without a "
        "resolvable category are grouped under `Unknown`.",
        "",
        "| Category | SFT rate (n) | DPO rate (n) |",
        "| --- | ---: | ---: |",
    ]
    all_categories = sorted(
        set(sft_metrics["hallucination_by_category"])
        | set(dpo_metrics["hallucination_by_category"])
    )
    for category in all_categories:
        sft_category = sft_metrics["hallucination_by_category"].get(category, {})
        dpo_category = dpo_metrics["hallucination_by_category"].get(category, {})
        sft_count = sft_category.get("scored_answers", 0)
        dpo_count = dpo_category.get("scored_answers", 0)
        sft_rate = display_rate(sft_category.get("hallucination_rate"))
        dpo_rate = display_rate(dpo_category.get("hallucination_rate"))
        lines.append(
            f"| {_markdown_cell(category)} | {sft_rate} (n={sft_count}) | "
            f"{dpo_rate} (n={dpo_count}) |"
        )
    if not all_categories:
        lines.append("| No scored non-refusal answers | n/a | n/a |")
    lines.extend(["", "## Paired examples", ""])
    lines.extend(
        _examples_table("DPO fixed an SFT error (up to 10 examples)", fixed[:10], categories)
    )
    lines.extend(
        _examples_table(
            "DPO made an SFT-correct answer worse (up to 5 examples)", worsened[:5], categories
        )
    )
    lines.extend(
        [
            "The example counts above reflect available paired test cases; no cases are invented "
            "to fill either sample.",
            "",
        ]
    )
    return "\n".join(lines)


def write_hallucination_report(
    sft_rows: Sequence[Mapping[str, Any]],
    dpo_rows: Sequence[Mapping[str, Any]],
    scorer: FaithfulnessScorer,
    output_path: str | Path = "reports/hallucination.md",
    *,
    threshold: float = 0.6,
) -> Path:
    """Write the rendered SFT/DPO analysis to Markdown."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_hallucination_report(sft_rows, dpo_rows, scorer, threshold=threshold),
        encoding="utf-8",
    )
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the test-set SFT versus DPO hallucination report."
    )
    parser.add_argument("--runs-dir", default="reports/runs")
    parser.add_argument("--output", default="reports/hallucination.md")
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args(argv)
    _, sft_path = _latest_run("sft", Path(args.runs_dir))
    _, dpo_path = _latest_run("dpo", Path(args.runs_dir))
    sft_rows = _read_prediction_rows(sft_path)
    dpo_rows = _read_prediction_rows(dpo_path)
    output_path = write_hallucination_report(
        sft_rows,
        dpo_rows,
        NLIEntailmentScorer(),
        args.output,
        threshold=args.threshold,
    )
    print(f"Wrote hallucination report: {output_path}")


if __name__ == "__main__":
    main()

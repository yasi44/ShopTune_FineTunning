"""Tests for SFT/DPO hallucination reporting with fake Task C predictions."""

import json
from pathlib import Path

from shoptune.eval.hallucination_report import write_hallucination_report
from shoptune.eval.metrics_qa import REFUSAL_TEXT


class FakeFaithfulnessScorer:
    """Give unsupported fake answers low entailment scores."""

    def score(self, product_facts: list[str], answers: list[str]) -> list[float]:
        assert len(product_facts) == len(answers)
        return [0.1 if "unsupported" in answer else 0.9 for answer in answers]


def _qa_row(example_id: str, gold: str, prediction: str) -> dict[str, object]:
    return {
        "id": example_id,
        "task": "grounded_qa",
        "split": "test",
        "input": json.dumps(
            {"question": f"Question for {example_id}?", "product_facts": {"color": "blue"}}
        ),
        "gold_output": gold,
        "raw_prediction": prediction,
        "meta": {"product_id": "P-1"},
    }


def test_report_writes_metrics_category_rates_and_paired_error_examples(tmp_path: Path) -> None:
    sft_rows: list[dict[str, object]] = [
        _qa_row("fixed-hallucination", "The shirt is blue.", "unsupported color is red."),
        _qa_row("worsened-hallucination", "The shirt is blue.", "The shirt is blue."),
        _qa_row("fixed-refusal", REFUSAL_TEXT, "The product comes in blue."),
        _qa_row("fixed-false-refusal", "The shirt is blue.", REFUSAL_TEXT),
        {
            "id": "task-a-category",
            "task": "attribute_extraction",
            "gold_output": json.dumps(
                {
                    "brand": None,
                    "color": "blue",
                    "material": None,
                    "size": None,
                    "category": "Apparel",
                    "extra": {},
                }
            ),
            "meta": {"product_id": "P-1"},
        },
    ]
    dpo_rows = [
        _qa_row("fixed-hallucination", "The shirt is blue.", "The shirt is blue."),
        _qa_row("worsened-hallucination", "The shirt is blue.", "unsupported color is red."),
        _qa_row("fixed-refusal", REFUSAL_TEXT, REFUSAL_TEXT),
        _qa_row("fixed-false-refusal", "The shirt is blue.", "The shirt is blue."),
        sft_rows[-1],
    ]
    output_path = tmp_path / "reports" / "hallucination.md"

    result = write_hallucination_report(
        sft_rows,
        dpo_rows,
        FakeFaithfulnessScorer(),
        output_path,
        threshold=0.6,
    )

    report = result.read_text(encoding="utf-8")
    assert result == output_path
    assert "Faithfulness (non-refusal answers)" in report
    assert "Correct refusal rate" in report
    assert "False-refusal rate" in report
    assert "| Apparel | 33.3% (n=3) | 33.3% (n=3) |" in report
    assert "DPO fixed an SFT error (up to 10 examples) (3)" in report
    assert "DPO made an SFT-correct answer worse (up to 5 examples) (1)" in report
    assert "fixed-hallucination" in report
    assert "worsened-hallucination" in report

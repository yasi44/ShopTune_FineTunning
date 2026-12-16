"""Tests for raw teacher-distillation generation."""

from __future__ import annotations

import json
from typing import Any

from shoptune.data.io import write_jsonl
from shoptune.data.schemas import Example
from shoptune.data.synthetic import (
    filter_raw_qa,
    generate_raw_qa,
    load_teacher_prompt,
    parse_generation,
    prompt_hash,
    render_teacher_prompt,
)
from shoptune.eval.metrics_qa import REFUSAL_TEXT


class CannedTeacher:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        del prompt, system_prompt, temperature, max_tokens
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def fact_block(product_id: str = "P-1") -> dict[str, Any]:
    return {
        "product_id": product_id,
        "facts": [
            {"fact_id": f"{product_id}-title", "label": "title", "value": "Blue Shirt"},
            {"fact_id": f"{product_id}-color", "label": "color", "value": "Blue"},
        ],
    }


def valid_teacher_json(product_id: str = "P-1") -> str:
    return json.dumps(
        {
            "items": [
                {
                    "question": "What color is the shirt?",
                    "answer": "Blue.",
                    "supporting_fact_ids": [f"{product_id}-color"],
                },
                {
                    "question": "Which color does this shirt have?",
                    "answer": "It is blue.",
                    "supporting_fact_ids": [f"{product_id}-color"],
                },
                {
                    "question": "Is this shirt waterproof?",
                    "answer": REFUSAL_TEXT,
                    "supporting_fact_ids": [],
                },
            ]
        }
    )


def test_render_prompt_contains_ratio_and_fact_block() -> None:
    prompt = render_teacher_prompt(
        load_teacher_prompt(),
        fact_block(),
        0.25,
    )

    assert "25.0%" in prompt
    assert "P-1" in prompt
    assert "Blue Shirt" in prompt
    assert prompt_hash(prompt) == prompt_hash(prompt)


def test_fake_teacher_writes_three_raw_items(tmp_path) -> None:
    output_path = tmp_path / "qa_raw.jsonl"
    teacher = CannedTeacher([valid_teacher_json()])

    stats = generate_raw_qa(
        [fact_block()],
        teacher,
        output_path=output_path,
        teacher_model="fake-model",
        unanswerable_ratio=0.25,
    )

    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert stats.items == 3
    assert stats.unanswerable == 1
    assert stats.malformed == 0
    assert len(rows) == 3
    assert rows[2]["answer"] == REFUSAL_TEXT
    assert rows[2]["supporting_fact_ids"] == []
    assert rows[0]["meta"]["teacher_model"] == "fake-model"
    assert len(rows[0]["meta"]["prompt_hash"]) == 64


def test_malformed_json_is_skipped_and_counted(tmp_path) -> None:
    output_path = tmp_path / "qa_raw.jsonl"
    teacher = CannedTeacher(["this is not JSON"])

    stats = generate_raw_qa(
        [fact_block("P-2")],
        teacher,
        output_path=output_path,
        teacher_model="fake-model",
    )

    assert stats.products == 1
    assert stats.items == 0
    assert stats.malformed == 1
    assert output_path.read_text(encoding="utf-8") == ""


def test_parse_generation_rejects_unknown_fact_id() -> None:
    payload = json.dumps(
        {
            "items": [
                {
                    "question": "What color?",
                    "answer": "Blue",
                    "supporting_fact_ids": ["unknown"],
                },
                {
                    "question": "Can you name the color?",
                    "answer": "Blue",
                    "supporting_fact_ids": ["P-1-color"],
                },
                {
                    "question": "Is it waterproof?",
                    "answer": REFUSAL_TEXT,
                    "supporting_fact_ids": [],
                },
            ]
        }
    )

    try:
        parse_generation(payload, {"P-1-color"})
    except ValueError as error:
        assert "unknown fact IDs" in str(error)
    else:
        raise AssertionError("Expected an unknown fact ID to be rejected")


class FakeEntailmentScorer:
    def score(self, product_facts: list[str], answers: list[str]) -> list[float]:
        del product_facts
        return [0.1 if "unsupported" in answer else 0.9 for answer in answers]


def test_filter_rejects_one_row_per_filter_and_passes_good_row(tmp_path) -> None:
    fact_blocks_path = tmp_path / "catalog_facts.jsonl"
    fact_blocks_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "product_id": product_id,
                    "facts": [
                        {
                            "fact_id": f"{product_id}-color",
                            "label": "color",
                            "value": "Blue",
                        }
                    ],
                }
            )
            for product_id in ("good", "leak")
        )
        + "\n",
        encoding="utf-8",
    )

    raw_path = tmp_path / "qa_raw.jsonl"
    rows = [
        {
            "question": "What color is it?",
            "answer": "Blue.",
            "supporting_fact_ids": ["good-color"],
            "meta": {"product_id": "good"},
        },
        {
            "question": "Too long?",
            "answer": "word " * 81,
            "supporting_fact_ids": ["good-color"],
            "meta": {"product_id": "good"},
        },
        {
            "question": "Which color?",
            "answer": "Blue.",
            "supporting_fact_ids": [],
            "meta": {"product_id": "good"},
        },
        {
            "question": "What unsupported detail?",
            "answer": "unsupported claim",
            "supporting_fact_ids": ["good-color"],
            "meta": {"product_id": "good"},
        },
        {
            "question": "What color is it?",
            "answer": "Blue.",
            "supporting_fact_ids": ["good-color"],
            "meta": {"product_id": "good"},
        },
        {
            "question": "What color is the leaked shirt?",
            "answer": "Blue.",
            "supporting_fact_ids": ["leak-color"],
            "meta": {"product_id": "leak"},
        },
    ]
    raw_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    test_path = tmp_path / "test.jsonl"
    write_jsonl(
        test_path,
        [
            Example(
                id="test-leak",
                task="grounded_qa",
                system="Answer from facts.",
                input="Question",
                output=REFUSAL_TEXT,
                source="test",
                split="test",
                meta={"product_id": "leak"},
            )
        ],
    )

    output_path = tmp_path / "qa_filtered.jsonl"
    report_path = tmp_path / "synthetic_filter_report.json"
    report = filter_raw_qa(
        raw_path,
        fact_blocks_path,
        test_path,
        output_path=output_path,
        report_path=report_path,
        nli_scorer=FakeEntailmentScorer(),
        nli_threshold=0.6,
        near_duplicate_threshold=0.85,
    )

    filtered = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(filtered) == 1
    assert filtered[0]["question"] == "What color is it?"
    assert report["filters"]["schema_and_length"]["rejected"] == 1
    assert report["filters"]["fact_citations"]["rejected"] == 1
    assert report["filters"]["grounding_nli"]["rejected"] == 1
    assert report["filters"]["near_duplicate_question"]["rejected"] == 1
    assert report["filters"]["test_split_leakage"]["rejected"] == 1


def test_skip_nli_keeps_grounding_pass_when_scorer_is_skipped(tmp_path) -> None:
    fact_blocks_path = tmp_path / "facts.jsonl"
    fact_blocks_path.write_text(
        json.dumps(
            {
                "product_id": "P-1",
                "facts": [{"fact_id": "P-1-color", "label": "color", "value": "Blue"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_text(
        json.dumps(
            {
                "question": "What color?",
                "answer": "Blue.",
                "supporting_fact_ids": ["P-1-color"],
                "meta": {"product_id": "P-1"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = filter_raw_qa(
        raw_path,
        fact_blocks_path,
        None,
        output_path=tmp_path / "filtered.jsonl",
        report_path=tmp_path / "report.json",
        nli_scorer=FakeEntailmentScorer(),
        skip_nli=True,
    )

    assert report["output_rows"] == 1
    assert report["filters"]["grounding_nli"]["rejected"] == 0

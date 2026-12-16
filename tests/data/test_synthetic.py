"""Tests for raw teacher-distillation generation."""

from __future__ import annotations

import json
from typing import Any

from shoptune.data.synthetic import (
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

"""Tests for converting and merging filtered synthetic QA rows."""

from __future__ import annotations

import json
from pathlib import Path

from shoptune.data.build_qa import build_qa_examples, merge_qa_examples
from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example


def test_build_qa_formats_fact_block_and_unified_example(tmp_path: Path) -> None:
    facts_path = tmp_path / "catalog_facts.jsonl"
    facts_path.write_text(
        json.dumps(
            {
                "product_id": "P-1",
                "facts": [
                    {
                        "fact_id": "P-1-color",
                        "label": "color",
                        "value": "Blue",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    qa_path = tmp_path / "qa_filtered.jsonl"
    qa_path.write_text(
        json.dumps(
            {
                "question": "What color is it?",
                "answer": "Blue.",
                "supporting_fact_ids": ["P-1-color"],
                "meta": {
                    "product_id": "P-1",
                    "teacher_model": "fake-model",
                    "prompt_hash": "a" * 64,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    examples = build_qa_examples(qa_path, facts_path)

    assert len(examples) == 1
    example = examples[0]
    assert example.task == "grounded_qa"
    assert example.output == "Blue."
    assert example.meta["product_id"] == "P-1"
    assert "Question: What color is it?" in example.input
    assert "[P-1-color] color: Blue" in example.input


def test_merge_qa_examples_combines_task_a_b_and_c(tmp_path: Path) -> None:
    base_path = tmp_path / "deduped.jsonl"
    write_example = Example(
        id="task-a-1",
        task="attribute_extraction",
        system="Extract attributes.",
        input='{"product title":"Blue shirt"}',
        output='{"brand":"Acme","color":"blue","material":"cotton","size":null,'
        '"category":"shirt","extra":{}}',
        source="test",
        split="normalized",
        meta={"product_id": "P-1"},
    )
    from shoptune.data.io import write_jsonl

    write_jsonl(base_path, [write_example])

    fact_path = tmp_path / "facts.jsonl"
    fact_path.write_text(
        json.dumps(
            {
                "product_id": "P-1",
                "facts": [{"fact_id": "P-1-color", "label": "color", "value": "Blue"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text(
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
    output_path = tmp_path / "merged.jsonl"

    merged = merge_qa_examples(base_path, qa_path, fact_path, output_path)

    assert len(merged) == 2
    assert {example.task for example in merged} == {
        "attribute_extraction",
        "grounded_qa",
    }
    assert {read_jsonl(output_path)[index].task for index in range(2)} == {
        "attribute_extraction",
        "grounded_qa",
    }

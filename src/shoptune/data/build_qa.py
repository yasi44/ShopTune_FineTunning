"""Convert filtered synthetic QA rows into unified examples and merge them.

Inputs:
    Filtered QA JSONL, catalog fact blocks, and existing deduplicated examples.

Outputs:
    A merged unified JSONL file that contains Task C before product-level splitting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.prompts import GROUNDED_QA_SYSTEM_PROMPT
from shoptune.data.schemas import Example
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)


def format_fact_block(facts: list[dict[str, Any]]) -> str:
    """Format cited or available facts as a readable evidence block."""
    lines: list[str] = []
    for fact in facts:
        fact_id = fact.get("fact_id")
        label = fact.get("label")
        value = fact.get("value")
        if not all(isinstance(field, str) and field for field in (fact_id, label, value)):
            continue
        lines.append(f"- [{fact_id}] {label}: {value}")
    return "\n".join(lines)


def read_jsonl_objects(path: str | Path) -> list[dict[str, Any]]:
    """Read one JSON object per non-empty line."""
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{file_path}:{line_number}: line is not valid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_number}: QA row must be a JSON object")
            rows.append(row)
    return rows


def read_fact_blocks(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Map product IDs to their fact lists."""
    blocks: dict[str, list[dict[str, Any]]] = {}
    for block in read_jsonl_objects(path):
        product_id = block.get("product_id")
        facts = block.get("facts")
        if not isinstance(product_id, str) or not isinstance(facts, list):
            raise ValueError("fact block requires a product_id and a facts list")
        blocks[product_id.strip()] = [fact for fact in facts if isinstance(fact, dict)]
    return blocks


def build_qa_examples(
    filtered_qa_path: str | Path,
    fact_blocks_path: str | Path,
) -> list[Example]:
    """Convert filtered QA rows into canonical grounded_qa Examples."""
    fact_blocks = read_fact_blocks(fact_blocks_path)
    examples: list[Example] = []

    for row_number, row in enumerate(read_jsonl_objects(filtered_qa_path), start=1):
        question = row.get("question")
        answer = row.get("answer")
        meta = row.get("meta")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError(
                f"{filtered_qa_path}:{row_number}: question and answer must be strings"
            )
        if not isinstance(meta, dict):
            raise ValueError(f"{filtered_qa_path}:{row_number}: meta must be an object")
        product_id = meta.get("product_id")
        if not isinstance(product_id, str) or not product_id.strip():
            raise ValueError(f"{filtered_qa_path}:{row_number}: meta.product_id must be a string")

        facts = fact_blocks.get(product_id.strip())
        if facts is None:
            raise ValueError(
                f"{filtered_qa_path}:{row_number}: no fact block for product {product_id}"
            )
        fact_block = format_fact_block(facts)
        input_text = f"Question: {question}\n\nProduct facts:\n{fact_block}"
        digest = hashlib.sha256(f"{product_id}\0{question}\0{answer}".encode()).hexdigest()[:20]
        examples.append(
            Example(
                id=f"synthetic-{digest}",
                task="grounded_qa",
                system=GROUNDED_QA_SYSTEM_PROMPT,
                input=input_text,
                output=answer,
                source="synthetic-teacher",
                split="normalized",
                meta={
                    "product_id": product_id,
                    "supporting_fact_ids": row.get("supporting_fact_ids", []),
                    "teacher_model": meta.get("teacher_model"),
                    "prompt_hash": meta.get("prompt_hash"),
                },
            )
        )
    return examples


def merge_qa_examples(
    deduplicated_path: str | Path,
    filtered_qa_path: str | Path,
    fact_blocks_path: str | Path,
    output_path: str | Path,
) -> list[Example]:
    """Merge base Task A/B examples with converted Task C examples."""
    base_examples = read_jsonl(deduplicated_path)
    qa_examples = build_qa_examples(filtered_qa_path, fact_blocks_path)
    merged = [*base_examples, *qa_examples]
    write_jsonl(output_path, merged)
    LOGGER.info(
        "qa_examples_merged",
        base_examples=len(base_examples),
        qa_examples=len(qa_examples),
        merged_examples=len(merged),
    )
    return merged


app = typer.Typer(no_args_is_help=True)


@app.command()
def build(
    filtered_qa_path: Annotated[
        Path | None,
        typer.Option("--filtered-qa-path"),
    ] = None,
    fact_blocks_path: Annotated[
        Path | None,
        typer.Option("--fact-blocks-path"),
    ] = None,
    deduplicated_path: Annotated[
        Path | None,
        typer.Option("--deduplicated-path"),
    ] = None,
    output_path: Annotated[
        Path | None,
        typer.Option("--output-path"),
    ] = None,
) -> None:
    """Build and merge unified Task C examples before splitting."""
    config = load_config()
    interim_dir = Path(config.data.interim_dir)
    merge_qa_examples(
        deduplicated_path or interim_dir / "deduped.jsonl",
        filtered_qa_path or interim_dir / "qa_filtered.jsonl",
        fact_blocks_path or interim_dir / "catalog_facts.jsonl",
        output_path or interim_dir / "deduped_with_qa.jsonl",
    )


if __name__ == "__main__":
    app()

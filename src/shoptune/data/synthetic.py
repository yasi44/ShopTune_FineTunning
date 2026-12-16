"""Generate raw grounded-QA examples from catalog fact blocks.

This is the generation phase of teacher distillation. It asks a configured
OpenAI-compatible teacher for three JSON question/answer items per product,
then records valid raw items for later grounding filters.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Protocol

import typer
from pydantic import BaseModel, ConfigDict, ValidationError

from shoptune.data.teacher import TeacherClient
from shoptune.eval.metrics_qa import REFUSAL_TEXT
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "teacher_qa.md"


class Teacher(Protocol):
    """Generate text from one prompt."""

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return the teacher response text."""
        ...


class RawQAItem(BaseModel):
    """One raw teacher-generated question and answer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str
    answer: str
    supporting_fact_ids: list[str]


@dataclass(frozen=True)
class GenerationStats:
    """Summary counts for a generation run."""

    products: int
    items: int
    malformed: int
    unanswerable: int

    @property
    def unanswerable_ratio(self) -> float:
        """Return the observed unanswerable share, or zero for no items."""
        return self.unanswerable / self.items if self.items else 0.0


def load_teacher_prompt(path: str | Path = PROMPT_PATH) -> str:
    """Load the teacher question-generation prompt template."""
    prompt_path = Path(path)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"teacher prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def render_teacher_prompt(
    template: str,
    block: Mapping[str, Any],
    unanswerable_ratio: float,
) -> str:
    """Render one fact block into the teacher prompt."""
    if not 0.0 <= unanswerable_ratio <= 1.0:
        raise ValueError("synthetic_unanswerable_ratio must be between 0 and 1")
    facts_json = json.dumps(block["facts"], ensure_ascii=False, sort_keys=True)
    try:
        return template.format(
            unanswerable_ratio=unanswerable_ratio,
            product_id=str(block["product_id"]),
            facts_json=facts_json,
        )
    except KeyError as error:
        raise ValueError(f"teacher prompt contains unknown placeholder {error}") from error


def prompt_hash(prompt: str) -> str:
    """Return a stable SHA256 prompt hash."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_json_payload(response: str) -> Any:
    """Extract a JSON object or array from a teacher response."""
    text = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("teacher response is not valid JSON") from error


def parse_generation(
    response: str,
    valid_fact_ids: set[str],
) -> list[RawQAItem]:
    """Parse exactly three valid items from a teacher JSON response."""
    payload = extract_json_payload(response)
    raw_items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("teacher response must contain an items array")
    if len(raw_items) != 3:
        raise ValueError("teacher response must contain exactly three items")

    items: list[RawQAItem] = []
    for index, raw_item in enumerate(raw_items):
        try:
            item = RawQAItem.model_validate(raw_item)
        except ValidationError as error:
            raise ValueError(f"teacher item {index + 1} does not match the QA schema") from error

        if not item.question.strip():
            raise ValueError(f"teacher item {index + 1} has an empty question")
        if not item.answer.strip():
            raise ValueError(f"teacher item {index + 1} has an empty answer")

        is_unanswerable = item.answer == REFUSAL_TEXT
        if is_unanswerable:
            if item.supporting_fact_ids:
                raise ValueError("unanswerable teacher item must not cite facts")
        else:
            if not item.supporting_fact_ids:
                raise ValueError("answerable teacher item must cite at least one fact")
            unknown_ids = set(item.supporting_fact_ids) - valid_fact_ids
            if unknown_ids:
                raise ValueError(f"teacher item cites unknown fact IDs: {sorted(unknown_ids)}")
        items.append(item)
    return items


def read_fact_blocks(path: str | Path) -> list[dict[str, Any]]:
    """Read fact blocks in JSONL format."""
    file_path = Path(path)
    blocks: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                block = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{file_path}:{line_number}: line is not valid JSON") from error
            if not isinstance(block, dict):
                raise ValueError(f"{file_path}:{line_number}: fact block must be a JSON object")
            blocks.append(block)
    return blocks


def generate_raw_qa(
    fact_blocks: Sequence[Mapping[str, Any]],
    teacher: Teacher,
    *,
    output_path: str | Path,
    teacher_model: str,
    unanswerable_ratio: float = 0.25,
    product_limit: int | None = None,
    prompt_template: str | None = None,
) -> GenerationStats:
    """Generate and write raw QA records for selected fact blocks."""
    if not 0.0 <= unanswerable_ratio <= 1.0:
        raise ValueError("synthetic_unanswerable_ratio must be between 0 and 1")
    if product_limit is not None and product_limit < 0:
        raise ValueError("synthetic_product_limit cannot be negative")
    if not isinstance(teacher_model, str) or not teacher_model.strip():
        raise ValueError("teacher_model must be a non-empty string")

    template = prompt_template if prompt_template is not None else load_teacher_prompt()
    blocks = list(fact_blocks)
    if product_limit is not None:
        blocks = blocks[:product_limit]

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    item_count = 0
    malformed_count = 0
    unanswerable_count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as file:
        for block in blocks:
            rendered_prompt = render_teacher_prompt(template, block, unanswerable_ratio)
            rendered_hash = prompt_hash(rendered_prompt)
            try:
                response = teacher.generate(
                    rendered_prompt,
                    system_prompt="You generate only valid JSON grounded in supplied facts.",
                    temperature=0.0,
                )
                facts = block.get("facts")
                if not isinstance(facts, list):
                    raise ValueError("fact block facts must be a list")
                valid_ids = {
                    str(fact["fact_id"])
                    for fact in facts
                    if isinstance(fact, dict) and isinstance(fact.get("fact_id"), str)
                }
                items = parse_generation(response, valid_ids)
            except (ValueError, RuntimeError) as error:
                malformed_count += 1
                LOGGER.warning(
                    "synthetic_generation_skipped",
                    product_id=block.get("product_id"),
                    reason=str(error),
                )
                continue

            for item in items:
                if item.answer == REFUSAL_TEXT:
                    unanswerable_count += 1
                record = {
                    "question": item.question,
                    "answer": item.answer,
                    "supporting_fact_ids": item.supporting_fact_ids,
                    "meta": {
                        "product_id": block.get("product_id"),
                        "teacher_model": teacher_model,
                        "prompt_hash": rendered_hash,
                    },
                }
                file.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                file.write("\n")
                item_count += 1

    stats = GenerationStats(
        products=len(blocks),
        items=item_count,
        malformed=malformed_count,
        unanswerable=unanswerable_count,
    )
    LOGGER.info(
        "synthetic_generation_complete",
        products=stats.products,
        items=stats.items,
        malformed=stats.malformed,
        unanswerable=stats.unanswerable,
        unanswerable_ratio=stats.unanswerable_ratio,
    )
    return stats


app = typer.Typer(no_args_is_help=True)


@app.command()
def generate(
    mode: Annotated[str | None, typer.Option("--mode")] = None,
    input_path: Annotated[Path | None, typer.Option("--input-path")] = None,
    output_path: Annotated[Path | None, typer.Option("--output-path")] = None,
) -> None:
    """Generate raw Task C QA records from catalog fact blocks."""
    if mode is not None and mode not in ("smoke", "full"):
        raise typer.BadParameter("mode must be 'smoke' or 'full'")
    overrides = [f"mode={mode}"] if mode is not None else None
    config = load_config(overrides)
    configured_mode = config.mode.name
    if configured_mode not in ("smoke", "full"):
        raise ValueError(f"unsupported configured mode: {configured_mode}")

    data = config.data
    source_path = input_path or Path(data.interim_dir) / "catalog_facts.jsonl"
    destination = output_path or Path(data.interim_dir) / "qa_raw.jsonl"
    blocks = read_fact_blocks(source_path)
    if not blocks:
        raise ValueError(f"no catalog fact blocks found in {source_path}")

    teacher = TeacherClient(
        base_url=str(data.teacher_base_url),
        model=str(data.teacher_model),
        api_key_env=str(data.teacher_api_key_env),
        timeout=float(data.teacher_timeout_seconds),
        max_retries=int(data.teacher_max_retries),
        backoff_seconds=float(data.teacher_backoff_seconds),
        cache_dir=Path(str(data.teacher_cache_dir)),
        input_price_per_1k_tokens=float(data.teacher_input_price_per_1k_tokens),
        output_price_per_1k_tokens=float(data.teacher_output_price_per_1k_tokens),
    )
    generate_raw_qa(
        blocks,
        teacher,
        output_path=destination,
        teacher_model=str(data.teacher_model),
        unanswerable_ratio=float(data.synthetic_unanswerable_ratio),
        product_limit=(
            int(data.synthetic_product_limit) if data.synthetic_product_limit is not None else None
        ),
    )


if __name__ == "__main__":
    app()

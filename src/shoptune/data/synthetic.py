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
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from shoptune.data.dedup import near_dedup
from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example
from shoptune.data.teacher import TeacherClient
from shoptune.eval.metrics_qa import (
    REFUSAL_TEXT,
    EntailmentScorer,
    NLIEntailmentScorer,
)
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

    @field_validator("answer")
    @classmethod
    def answer_has_at_most_80_words(cls, value: str) -> str:
        """Reject answers longer than the grounded-QA limit."""
        if len(value.split()) > 80:
            raise ValueError("answer must be at most 80 words")
        return value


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


class FilterStats:
    """Counts and rates for ordered synthetic QA filters."""

    def __init__(self, input_rows: int) -> None:
        self.input_rows = input_rows
        self.output_rows = 0
        self.stage_inputs = {
            "schema_and_length": 0,
            "fact_citations": 0,
            "grounding_nli": 0,
            "near_duplicate_question": 0,
            "test_split_leakage": 0,
        }
        self.rejections = {
            "schema_and_length": 0,
            "fact_citations": 0,
            "grounding_nli": 0,
            "near_duplicate_question": 0,
            "test_split_leakage": 0,
        }

    def report(self) -> dict[str, Any]:
        """Serialize input, output, rejection counts, and rejection rates."""
        filters: dict[str, dict[str, int | float]] = {}
        for name, rejected in self.rejections.items():
            stage_input = self.stage_inputs[name]
            filters[name] = {
                "rejected": rejected,
                "rate": rejected / stage_input if stage_input else 0.0,
            }
        return {
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "filters": filters,
            "total_rejected": sum(self.rejections.values()),
        }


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


def read_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read raw or filtered synthetic QA JSONL rows."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"synthetic QA file not found: {file_path}")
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
                raise ValueError(f"{file_path}:{line_number}: synthetic QA row must be an object")
            rows.append(row)
    return rows


def read_fact_map(path: str | Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Build global fact text and product-to-fact-ID lookup maps."""
    fact_text: dict[str, str] = {}
    product_facts: dict[str, set[str]] = {}
    for block in read_fact_blocks(path):
        product_id = str(block.get("product_id", "")).strip()
        fact_ids: set[str] = set()
        facts = block.get("facts")
        if not isinstance(facts, list):
            continue
        for fact in facts:
            if not isinstance(fact, dict):
                continue
            fact_id = fact.get("fact_id")
            if not isinstance(fact_id, str):
                continue
            fact_ids.add(fact_id)
            label = str(fact.get("label", "")).strip()
            value = str(fact.get("value", "")).strip()
            fact_text[fact_id] = f"{label}: {value}" if label else value
        if product_id:
            product_facts.setdefault(product_id, set()).update(fact_ids)
    return fact_text, product_facts


def _normalized_product_id(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().casefold()
    return normalized or None


def _test_split_product_ids(test_path: str | Path) -> set[str]:
    """Read product IDs from the frozen test split."""
    path = Path(test_path)
    if not path.exists():
        return set()
    return {
        normalized
        for example in read_jsonl(path)
        if (normalized := _normalized_product_id(example.meta.get("product_id"))) is not None
    }


def filter_raw_qa(
    raw_path: str | Path,
    fact_blocks_path: str | Path,
    test_split_path: str | Path | None,
    *,
    output_path: str | Path,
    report_path: str | Path,
    nli_scorer: EntailmentScorer | None = None,
    nli_threshold: float = 0.6,
    near_duplicate_threshold: float = 0.85,
    skip_nli: bool = False,
) -> dict[str, Any]:
    """Apply ordered grounding filters to raw synthetic QA rows."""
    if not 0.0 <= nli_threshold <= 1.0:
        raise ValueError("synthetic_nli_threshold must be between 0 and 1")
    if not 0.0 < near_duplicate_threshold < 1.0:
        raise ValueError("near_duplicate_threshold must be greater than 0 and less than 1")

    raw_rows = read_jsonl_rows(raw_path)
    fact_text, product_facts = read_fact_map(fact_blocks_path)
    test_product_ids = (
        _test_split_product_ids(test_split_path) if test_split_path is not None else set()
    )
    stats = FilterStats(len(raw_rows))

    schema_valid: list[dict[str, Any]] = []
    stats.stage_inputs["schema_and_length"] = len(raw_rows)
    for row in raw_rows:
        try:
            item = RawQAItem.model_validate(
                {
                    "question": row.get("question"),
                    "answer": row.get("answer"),
                    "supporting_fact_ids": row.get("supporting_fact_ids"),
                }
            )
            if not item.question.strip():
                raise ValueError("question must be non-empty")
        except (ValidationError, ValueError):
            stats.rejections["schema_and_length"] += 1
            continue
        row_copy = dict(row)
        row_copy["question"] = item.question
        row_copy["answer"] = item.answer
        row_copy["supporting_fact_ids"] = item.supporting_fact_ids
        schema_valid.append(row_copy)

    citation_valid: list[dict[str, Any]] = []
    stats.stage_inputs["fact_citations"] = len(schema_valid)
    for row in schema_valid:
        answer = str(row["answer"])
        fact_ids = row["supporting_fact_ids"]
        if not isinstance(fact_ids, list) or not all(
            isinstance(fact_id, str) for fact_id in fact_ids
        ):
            stats.rejections["fact_citations"] += 1
            continue

        meta = row.get("meta")
        product_id = meta.get("product_id") if isinstance(meta, dict) else None
        product_id_text = str(product_id).strip() if product_id is not None else ""
        existing_ids = product_facts.get(product_id_text, set())

        if answer == REFUSAL_TEXT:
            if fact_ids:
                stats.rejections["fact_citations"] += 1
                continue
        else:
            if not fact_ids:
                stats.rejections["fact_citations"] += 1
                continue
            if any(fact_id not in existing_ids for fact_id in fact_ids):
                stats.rejections["fact_citations"] += 1
                continue
        citation_valid.append(row)

    grounding_valid: list[dict[str, Any]] = []
    stats.stage_inputs["grounding_nli"] = len(citation_valid)
    if skip_nli or nli_scorer is None:
        grounding_valid = citation_valid
    else:
        answerable_rows = [row for row in citation_valid if row["answer"] != REFUSAL_TEXT]
        premises: list[str] = []
        for row in answerable_rows:
            fact_ids = row["supporting_fact_ids"]
            premises.append(
                " ".join(fact_text[fact_id] for fact_id in fact_ids if fact_id in fact_text)
            )
        answers = [str(row["answer"]) for row in answerable_rows]
        scores = nli_scorer.score(premises, answers)
        if len(scores) != len(answerable_rows):
            raise ValueError("NLI scorer returned a different number of scores than requested")
        score_by_row = {id(row): score for row, score in zip(answerable_rows, scores, strict=True)}
        for row in citation_valid:
            if row["answer"] == REFUSAL_TEXT:
                grounding_valid.append(row)
            elif score_by_row[id(row)] >= nli_threshold:
                grounding_valid.append(row)
            else:
                stats.rejections["grounding_nli"] += 1

    dedup_examples: list[Example] = []
    dedup_rows: dict[str, dict[str, Any]] = {}
    stats.stage_inputs["near_duplicate_question"] = len(grounding_valid)
    for index, row in enumerate(grounding_valid):
        example_id = f"synthetic-{index}"
        meta = row.get("meta")
        product_id = meta.get("product_id") if isinstance(meta, dict) else None
        dedup_examples.append(
            Example(
                id=example_id,
                task="grounded_qa",
                system="Answer using only supplied product facts.",
                input=str(row["question"]),
                output="",
                source="teacher",
                split="train",
                meta={"product_id": product_id},
            )
        )
        dedup_rows[example_id] = row
    kept_examples, duplicate_count = near_dedup(
        dedup_examples,
        threshold=near_duplicate_threshold,
    )
    stats.rejections["near_duplicate_question"] = duplicate_count
    dedup_valid = [dedup_rows[example.id] for example in kept_examples]

    filtered: list[dict[str, Any]] = []
    stats.stage_inputs["test_split_leakage"] = len(dedup_valid)
    for row in dedup_valid:
        meta = row.get("meta")
        product_id = meta.get("product_id") if isinstance(meta, dict) else None
        normalized = _normalized_product_id(product_id)
        if normalized is not None and normalized in test_product_ids:
            stats.rejections["test_split_leakage"] += 1
            continue
        filtered.append(row)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as file:
        for row in filtered:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            file.write("\n")

    stats.output_rows = len(filtered)
    report_destination = Path(report_path)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.write_text(
        json.dumps(stats.report(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("synthetic_filter_complete", **stats.report())
    return stats.report()


app = typer.Typer(no_args_is_help=True)


@app.command("filter")
def filter_synthetic(
    mode: Annotated[str | None, typer.Option("--mode")] = None,
    input_path: Annotated[Path | None, typer.Option("--input-path")] = None,
    fact_blocks_path: Annotated[Path | None, typer.Option("--fact-blocks-path")] = None,
    test_split_path: Annotated[Path | None, typer.Option("--test-split-path")] = None,
    output_path: Annotated[Path | None, typer.Option("--output-path")] = None,
    report_path: Annotated[Path | None, typer.Option("--report-path")] = None,
    skip_nli: Annotated[
        bool,
        typer.Option(
            "--skip-nli",
            help="Skip the NLI grounding check, for example in smoke/offline runs.",
        ),
    ] = False,
) -> None:
    """Filter raw teacher-generated Task C QA rows."""
    if mode is not None and mode not in ("smoke", "full"):
        raise typer.BadParameter("mode must be 'smoke' or 'full'")
    overrides = [f"mode={mode}"] if mode is not None else None
    config = load_config(overrides)
    configured_mode = config.mode.name
    if configured_mode not in ("smoke", "full"):
        raise ValueError(f"unsupported configured mode: {configured_mode}")

    data = config.data
    source_path = input_path or Path(data.interim_dir) / "qa_raw.jsonl"
    facts_path = fact_blocks_path or Path(data.interim_dir) / "catalog_facts.jsonl"
    test_path = (
        test_split_path if test_split_path is not None else Path(data.processed_dir) / "test.jsonl"
    )
    destination = output_path or Path(data.interim_dir) / "qa_filtered.jsonl"
    filter_report = report_path or Path("data/reports/synthetic_filter_report.json")

    nli_scorer: EntailmentScorer | None = None
    nli_enabled = bool(data.synthetic_nli_enabled) and not skip_nli
    if nli_enabled:
        nli_scorer = NLIEntailmentScorer(model_name=str(data.synthetic_nli_model))

    filter_raw_qa(
        source_path,
        facts_path,
        test_path,
        output_path=destination,
        report_path=filter_report,
        nli_scorer=nli_scorer,
        nli_threshold=float(data.synthetic_nli_threshold),
        near_duplicate_threshold=float(data.near_duplicate_threshold),
        skip_nli=skip_nli,
    )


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

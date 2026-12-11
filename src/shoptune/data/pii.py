"""Scrub personally identifying text from cleaned examples and catalog facts.

Regex detection always runs locally. When Presidio is installed, its analyzer
adds candidate detections; Task A outputs are redacted only for PII also found
in the corresponding input.

Inputs:
    Cleaned Example JSONL and question-free catalog fact JSONL.

Outputs:
    PII-scrubbed JSONL files and a per-type redaction count report.
"""

import importlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import typer

from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

PiiType = Literal["email", "phone", "address"]
_PII_TYPES: tuple[PiiType, ...] = ("email", "phone", "address")
_PLACEHOLDERS: dict[PiiType, str] = {
    "email": "<EMAIL>",
    "phone": "<PHONE>",
    "address": "<ADDRESS>",
}
_EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
    re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_ADDRESS_PATTERN = re.compile(
    r"(?<![\w-])\d{1,6}[A-Za-z]?\s+"
    r"(?:[A-Za-z0-9.'#-]+\s+){0,5}"
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|"
    r"court|ct|circle|cir|way|parkway|pkwy|highway|hwy)\b\.?"
    r"(?:\s*,?\s*(?:apt|apartment|unit|suite|ste)\s*#?\s*[\w-]+)?",
    re.IGNORECASE,
)
_PRODUCT_REFERENCE_CONTEXT = re.compile(
    r"\b(?:model(?:\s+(?:number|no\.?))?|sku|"
    r"part(?:\s+(?:number|no\.?))?|item(?:\s+(?:number|no\.?))?|"
    r"dimensions?|measurements?)\s*[:#-]?\s*$",
    re.IGNORECASE,
)
_METADATA_ID_KEYS = {"product_id", "query_id", "source_row_indices", "product_locale"}
LOGGER = get_logger(__name__)


class _RecognizerResult(Protocol):
    """Describe the Presidio result fields used by this module."""

    start: int
    end: int
    entity_type: str


class _Analyzer(Protocol):
    """Describe the small part of Presidio's analyzer interface we use."""

    def analyze(
        self,
        text: str,
        language: str,
        entities: list[str],
    ) -> Sequence[_RecognizerResult]:
        """Return PII spans detected in the supplied text."""


@dataclass(frozen=True)
class _Match:
    """Represent one non-overlapping PII span in a text string.

    Args:
        start: Inclusive span start.
        end: Exclusive span end.
        pii_type: Detected PII category.

    Returns:
        An immutable match record.

    Raises:
        None.

    Example:
        >>> _Match(0, 15, "email").pii_type
        'email'
    """

    start: int
    end: int
    pii_type: PiiType


def _create_presidio_analyzer() -> _Analyzer | None:
    """Load Presidio if installed, otherwise log the regex-only fallback.

    Args:
        None.

    Returns:
        A Presidio analyzer, or None when the optional dependency is unavailable.

    Raises:
        ImportError: If the installed module does not expose AnalyzerEngine.

    Example:
        >>> analyzer = _create_presidio_analyzer()
    """
    try:
        presidio_module = importlib.import_module("presidio_analyzer")
    except ImportError:
        LOGGER.warning(
            "presidio_not_installed",
            fallback="regex_only",
            install_command='python -m pip install -e ".[pii]"',
        )
        return None

    analyzer_type = getattr(presidio_module, "AnalyzerEngine", None)
    if analyzer_type is None:
        raise ImportError("presidio_analyzer is installed but does not expose AnalyzerEngine")
    try:
        return cast(_Analyzer, analyzer_type())
    except (ImportError, OSError, ValueError) as error:
        LOGGER.warning(
            "presidio_initialization_failed",
            error=str(error),
            fallback="regex_only",
            guidance="Install the Presidio English NLP model to enable its analyzer.",
        )
        return None


def _looks_like_product_reference(text: str, start: int, end: int) -> bool:
    """Reject phone/address candidates immediately following product labels.

    Args:
        text: Full text containing a candidate span.
        start: Inclusive candidate start.
        end: Exclusive candidate end.

    Returns:
        True when nearby context indicates a model, SKU, or dimension value.

    Raises:
        None.

    Example:
        >>> _looks_like_product_reference("Model number 123-456-7890", 13, 25)
        True
    """
    prefix = text[max(0, start - 60) : start]
    span_text = text[start:end]
    return bool(
        _PRODUCT_REFERENCE_CONTEXT.search(prefix)
        or re.match(r"\s*(?:model|sku|part number|item number|dimensions?)\b", span_text, re.I)
    )


def _collect_matches(text: str, analyzer: _Analyzer | None) -> list[_Match]:
    """Collect and de-duplicate regex and optional Presidio detections.

    Args:
        text: Text to inspect.
        analyzer: Optional Presidio analyzer.

    Returns:
        Ordered non-overlapping PII spans.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> [match.pii_type for match in _collect_matches("a@b.com", None)]
        ['email']
    """
    candidates: set[tuple[int, int, PiiType]] = set()
    for match in _EMAIL_PATTERN.finditer(text):
        candidates.add((match.start(), match.end(), "email"))
    for match in _PHONE_PATTERN.finditer(text):
        if not _looks_like_product_reference(
            text,
            match.start(),
            match.end(),
        ):
            candidates.add((match.start(), match.end(), "phone"))
    for match in _ADDRESS_PATTERN.finditer(text):
        if not _looks_like_product_reference(
            text,
            match.start(),
            match.end(),
        ):
            candidates.add((match.start(), match.end(), "address"))

    if analyzer is not None:
        entity_types: dict[str, PiiType] = {
            "EMAIL_ADDRESS": "email",
            "PHONE_NUMBER": "phone",
            "ADDRESS": "address",
        }
        for result in analyzer.analyze(
            text=text,
            language="en",
            entities=list(entity_types),
        ):
            detected_type = entity_types.get(result.entity_type)
            if (
                detected_type is None
                or result.start < 0
                or result.end <= result.start
                or result.end > len(text)
            ):
                continue
            if detected_type in ("phone", "address") and _looks_like_product_reference(
                text,
                result.start,
                result.end,
            ):
                continue
            candidates.add((result.start, result.end, detected_type))

    priority = {"email": 0, "phone": 1, "address": 2}
    ordered = sorted(
        candidates,
        key=lambda item: (item[0], priority[item[2]], -(item[1] - item[0])),
    )
    matches: list[_Match] = []
    for start, end, pii_type in ordered:
        if matches and start < matches[-1].end:
            continue
        matches.append(_Match(start=start, end=end, pii_type=pii_type))
    return matches


def _scrub_text(
    text: str,
    analyzer: _Analyzer | None,
) -> tuple[str, Counter[PiiType], dict[str, tuple[PiiType, str]]]:
    """Replace all detected PII with typed placeholders.

    Args:
        text: Text to inspect and redact.
        analyzer: Optional Presidio analyzer.

    Returns:
        Redacted text, occurrence counts, and replacements keyed by normalized value.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> _scrub_text("Contact a@shop.example", None)[0]
        'Contact <EMAIL>'
    """
    matches = _collect_matches(text, analyzer)
    counts: Counter[PiiType] = Counter()
    replacements: dict[str, tuple[PiiType, str]] = {}
    redacted = text
    for match in reversed(matches):
        original = text[match.start : match.end]
        placeholder = _PLACEHOLDERS[match.pii_type]
        redacted = redacted[: match.start] + placeholder + redacted[match.end :]
        replacements[original.casefold()] = (match.pii_type, placeholder)
        counts[match.pii_type] += 1
    return redacted, counts, replacements


def _combine_counts(target: Counter[PiiType], addition: Counter[PiiType]) -> None:
    """Add per-type occurrence counts to an aggregate counter.

    Args:
        target: Counter being accumulated.
        addition: Per-operation counts to add.

    Returns:
        None.

    Raises:
        None.

    Example:
        >>> counts = Counter()
        >>> _combine_counts(counts, Counter({"email": 1}))
        >>> counts["email"]
        1
    """
    target.update(addition)


def _scrub_nested(
    value: Any,
    analyzer: _Analyzer | None,
) -> tuple[Any, Counter[PiiType], dict[str, tuple[PiiType, str]]]:
    """Scrub PII in string values inside JSON-like structures.

    Args:
        value: JSON-compatible scalar, mapping, or list.
        analyzer: Optional Presidio analyzer.

    Returns:
        Scrubbed structure, occurrence counts, and found-value replacements.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> _scrub_nested({"contact": "a@shop.example"}, None)[0]
        {'contact': '<EMAIL>'}
    """
    counts: Counter[PiiType] = Counter()
    replacements: dict[str, tuple[PiiType, str]] = {}
    if isinstance(value, str):
        scrubbed, counts, replacements = _scrub_text(value, analyzer)
        return scrubbed, counts, replacements
    if isinstance(value, Mapping):
        scrubbed_mapping: dict[Any, Any] = {}
        for key, item in value.items():
            scrubbed_item, item_counts, item_replacements = _scrub_nested(item, analyzer)
            scrubbed_mapping[key] = scrubbed_item
            _combine_counts(counts, item_counts)
            replacements.update(item_replacements)
        return scrubbed_mapping, counts, replacements
    if isinstance(value, list):
        scrubbed_list: list[Any] = []
        for item in value:
            scrubbed_item, item_counts, item_replacements = _scrub_nested(item, analyzer)
            scrubbed_list.append(scrubbed_item)
            _combine_counts(counts, item_counts)
            replacements.update(item_replacements)
        return scrubbed_list, counts, replacements
    return value, counts, replacements


def _scrub_json_text(
    text: str,
    analyzer: _Analyzer | None,
) -> tuple[str, Counter[PiiType], dict[str, tuple[PiiType, str]]]:
    """Scrub plain text or string values in serialized JSON.

    Args:
        text: Plain text or JSON serialization of a nested input/output value.
        analyzer: Optional Presidio analyzer.

    Returns:
        Redacted text, occurrence counts, and found-value replacements.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> _scrub_json_text('{"title":"Email a@shop.example"}', None)[0]
        '{"title": "Email <EMAIL>"}'
    """
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _scrub_text(text, analyzer)
    scrubbed, counts, replacements = _scrub_nested(parsed, analyzer)
    return json.dumps(scrubbed, ensure_ascii=False), counts, replacements


def _replace_known_text(
    text: str,
    replacements: Mapping[str, tuple[PiiType, str]],
) -> tuple[str, Counter[PiiType]]:
    """Replace only PII values previously detected in the Task A input.

    Args:
        text: Output string to update.
        replacements: Input-detected values and their typed placeholders.

    Returns:
        Updated text and the number of replacements made by type.

    Raises:
        None.

    Example:
        >>> _replace_known_text("a@shop.example", {"a@shop.example": ("email", "<EMAIL>")})[0]
        '<EMAIL>'
    """
    counts: Counter[PiiType] = Counter()
    scrubbed = text
    for value, (pii_type, placeholder) in sorted(
        replacements.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        pattern = re.compile(rf"(?<!\w){re.escape(value)}(?!\w)", re.IGNORECASE)
        scrubbed, count = pattern.subn(placeholder, scrubbed)
        counts[pii_type] += count
    return scrubbed, counts


def _replace_known_nested(
    value: Any,
    replacements: Mapping[str, tuple[PiiType, str]],
) -> tuple[Any, Counter[PiiType]]:
    """Apply input-derived PII replacements to Task A output values only.

    Args:
        value: JSON-compatible output value.
        replacements: PII values found in the corresponding input.

    Returns:
        Output structure with matching values replaced and per-type counts.

    Raises:
        None.

    Example:
        >>> known = {"a@shop.example": ("email", "<EMAIL>")}
        >>> _replace_known_nested({"brand": "a@shop.example"}, known)[0]
        {'brand': '<EMAIL>'}
    """
    counts: Counter[PiiType] = Counter()
    if isinstance(value, str):
        replaced, counts = _replace_known_text(value, replacements)
        return replaced, counts
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            replaced, item_counts = _replace_known_nested(item, replacements)
            result[key] = replaced
            _combine_counts(counts, item_counts)
        return result, counts
    if isinstance(value, list):
        result_list: list[Any] = []
        for item in value:
            replaced, item_counts = _replace_known_nested(item, replacements)
            result_list.append(replaced)
            _combine_counts(counts, item_counts)
        return result_list, counts
    return value, counts


def _scrub_task_a_output(
    output: str,
    replacements: Mapping[str, tuple[PiiType, str]],
) -> tuple[str, Counter[PiiType]]:
    """Redact Task A output only for values already scrubbed in its input.

    Args:
        output: Serialized Task A output.
        replacements: Input-detected values and their typed placeholders.

    Returns:
        Serialized output and counts for output replacements.

    Raises:
        None.

    Example:
        >>> known = {"a@shop.example": ("email", "<EMAIL>")}
        >>> _scrub_task_a_output('{"brand":"a@shop.example"}', known)[0]
        '{"brand": "<EMAIL>"}'
    """
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        redacted, counts = _replace_known_text(output, replacements)
        return redacted, counts
    redacted, counts = _replace_known_nested(parsed, replacements)
    return json.dumps(redacted, ensure_ascii=False), counts


def _scrub_metadata(
    metadata: Mapping[str, Any],
    analyzer: _Analyzer | None,
) -> tuple[dict[str, Any], Counter[PiiType]]:
    """Scrub free-text metadata while preserving linkage identifiers.

    Args:
        metadata: Example metadata mapping.
        analyzer: Optional Presidio analyzer.

    Returns:
        Scrubbed metadata and per-type counts.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> _scrub_metadata({"product_id": "123-456-7890", "note": "a@shop.example"}, None)[0]
        {'product_id': '123-456-7890', 'note': '<EMAIL>'}
    """
    cleaned: dict[str, Any] = {}
    counts: Counter[PiiType] = Counter()
    for key, value in metadata.items():
        if key in _METADATA_ID_KEYS:
            cleaned[key] = value
            continue
        scrubbed, item_counts, _ = _scrub_nested(value, analyzer)
        cleaned[key] = scrubbed
        _combine_counts(counts, item_counts)
    return cleaned, counts


def scrub_examples(
    examples: Iterable[Example],
    analyzer: _Analyzer | None,
) -> tuple[list[Example], Counter[PiiType]]:
    """Scrub model-visible fields and free-text metadata from Examples.

    Args:
        examples: Cleaned Example rows.
        analyzer: Optional Presidio analyzer; regex detection always runs.

    Returns:
        Scrubbed Examples and counts of all redacted occurrences.

    Raises:
        pydantic.ValidationError: If a redacted row violates the Example schema.
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> scrubbed, counts = scrub_examples(examples, analyzer=None)
    """
    scrubbed_examples: list[Example] = []
    total_counts: Counter[PiiType] = Counter()
    for example in examples:
        system, system_counts, _ = _scrub_text(example.system, analyzer)
        input_text, input_counts, input_replacements = _scrub_json_text(example.input, analyzer)
        if example.task == "attribute_extraction":
            output, output_counts = _scrub_task_a_output(example.output, input_replacements)
        else:
            output, output_counts, _ = _scrub_json_text(example.output, analyzer)
        metadata, metadata_counts = _scrub_metadata(example.meta, analyzer)

        _combine_counts(total_counts, system_counts)
        _combine_counts(total_counts, input_counts)
        _combine_counts(total_counts, output_counts)
        _combine_counts(total_counts, metadata_counts)
        scrubbed_examples.append(
            example.model_copy(
                update={
                    "system": system,
                    "input": input_text,
                    "output": output,
                    "meta": metadata,
                }
            )
        )
    return scrubbed_examples, total_counts


def scrub_catalog_rows(
    rows: Iterable[Mapping[str, str]],
    analyzer: _Analyzer | None,
) -> tuple[list[dict[str, str]], Counter[PiiType]]:
    """Scrub free-text catalog facts while preserving product identifiers.

    Args:
        rows: Catalog records with product_id, facts, and source fields.
        analyzer: Optional Presidio analyzer; regex detection always runs.

    Returns:
        Scrubbed catalog records and counts of redacted fact occurrences.

    Raises:
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> rows = [{"product_id": "p1", "facts": "a@shop.example", "source": "test"}]
        >>> scrub_catalog_rows(rows, None)
    """
    scrubbed_rows: list[dict[str, str]] = []
    counts: Counter[PiiType] = Counter()
    for row in rows:
        facts, row_counts, _ = _scrub_text(row["facts"], analyzer)
        _combine_counts(counts, row_counts)
        scrubbed_rows.append(
            {
                "product_id": row["product_id"],
                "facts": facts,
                "source": row["source"],
            }
        )
    return scrubbed_rows, counts


def _read_catalog_jsonl(path: Path) -> list[dict[str, str]]:
    """Read and validate the small catalog-fact JSONL record shape.

    Args:
        path: Catalog JSONL file to read.

    Returns:
        Product ID, facts, and source dictionaries.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a line is malformed or lacks required string fields.

    Example:
        >>> _read_catalog_jsonl(Path("data/interim/catalog.jsonl"))
    """
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: line is not valid JSON") from error
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) for field in ("product_id", "facts", "source")
            ):
                raise ValueError(
                    f"{path}:{line_number}: catalog row requires string product_id, facts, source"
                )
            rows.append(
                {
                    "product_id": row["product_id"],
                    "facts": row["facts"],
                    "source": row["source"],
                }
            )
    return rows


def _write_catalog_jsonl(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    """Write catalog records as UTF-8 JSONL.

    Args:
        path: Destination catalog JSONL file.
        rows: Scrubbed product records.

    Returns:
        None.

    Raises:
        OSError: If the output file cannot be written.

    Example:
        >>> _write_catalog_jsonl(Path("data/interim/catalog_pii_scrubbed.jsonl"), rows)
    """
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def scrub_files(
    examples_path: Path,
    catalog_path: Path,
    examples_output_path: Path,
    catalog_output_path: Path,
    report_path: Path,
    analyzer: _Analyzer | None,
) -> dict[str, Any]:
    """Scrub Example and catalog files and write per-type occurrence counts.

    Args:
        examples_path: Cleaned Example JSONL input.
        catalog_path: Question-free catalog JSONL input.
        examples_output_path: Destination for scrubbed Examples.
        catalog_output_path: Destination for scrubbed catalog facts.
        report_path: Destination for the JSON report.
        analyzer: Optional Presidio analyzer; regex detection always runs.

    Returns:
        Report with input/output row counts and PII occurrences by type.

    Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If an input JSONL file is malformed.
        pydantic.ValidationError: If a scrubbed Example violates its schema.
        Exception: If an installed Presidio analyzer fails during analysis.

    Example:
        >>> scrub_files(cleaned_path, catalog_path, output_path, facts_path, report_path, None)
    """
    examples = read_jsonl(examples_path)
    catalog_rows = _read_catalog_jsonl(catalog_path)
    scrubbed_examples, example_counts = scrub_examples(examples, analyzer)
    scrubbed_catalog, catalog_counts = scrub_catalog_rows(catalog_rows, analyzer)
    total_counts = example_counts + catalog_counts

    examples_output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(examples_output_path, scrubbed_examples)
    _write_catalog_jsonl(catalog_output_path, scrubbed_catalog)

    report: dict[str, Any] = {
        "example_rows": len(examples),
        "catalog_rows": len(catalog_rows),
        "presidio_enabled": analyzer is not None,
        "scrubbed_values": {pii_type: total_counts[pii_type] for pii_type in _PII_TYPES},
        "scrubbed_values_by_file": {
            "examples": {pii_type: example_counts[pii_type] for pii_type in _PII_TYPES},
            "catalog": {pii_type: catalog_counts[pii_type] for pii_type in _PII_TYPES},
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("pii_scrub_complete", **report)
    return report


app = typer.Typer(no_args_is_help=True)


@app.command()
def scrub() -> None:
    """Scrub the configured cleaned-example and catalog files.

    Args:
        None.

    Returns:
        None.

    Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If an input JSONL file is malformed.
        pydantic.ValidationError: If a scrubbed Example violates its schema.

    Example:
        ``python -m shoptune.data.pii``
    """
    config = load_config()
    interim_dir = Path(config.data.interim_dir)
    analyzer = _create_presidio_analyzer()
    scrub_files(
        examples_path=interim_dir / "cleaned.jsonl",
        catalog_path=interim_dir / "catalog.jsonl",
        examples_output_path=interim_dir / "pii_scrubbed.jsonl",
        catalog_output_path=interim_dir / "catalog_pii_scrubbed.jsonl",
        report_path=Path(config.data.reports_dir) / "pii_report.json",
        analyzer=analyzer,
    )


if __name__ == "__main__":
    app()

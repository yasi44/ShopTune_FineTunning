"""Clean normalized ShopTune examples before later data-processing steps.

This module removes markup, normalizes text, enforces configured size limits,
and validates task outputs so poor examples do not enter the training data.

Inputs:
    Validated Example records from ``data/interim/normalized.jsonl``.

Outputs:
    Cleaned Example records and a JSON report of dropped rows.
"""

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

import typer
from pydantic import ValidationError

from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

DropReason = Literal["empty", "too_long", "invalid_task_output", "hallucinated_value"]
DROP_REASONS: tuple[DropReason, ...] = (
    "empty",
    "too_long",
    "invalid_task_output",
    "hallucinated_value",
)
LOGGER = get_logger(__name__)


class _HTMLTextParser(HTMLParser):
    """Collect visible text segments while discarding HTML markup.

    Args:
        None.

    Returns:
        An HTML parser whose ``parts`` contain text nodes.

    Raises:
        None.

    Example:
        >>> parser = _HTMLTextParser()
        >>> parser.feed("<b>shirt</b>")
        >>> parser.parts
        ['shirt']
    """

    def __init__(self) -> None:
        """Initialize the parser and its text buffer.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Example:
            >>> _HTMLTextParser().parts
            []
        """
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        """Append a text node found between markup tags.

        Args:
            data: Text content from the HTML parser.

        Returns:
            None.

        Raises:
            None.

        Example:
            >>> parser = _HTMLTextParser()
            >>> parser.handle_data("shirt")
            >>> parser.parts
            ['shirt']
        """
        self.parts.append(data)


def _clean_text(value: str) -> str:
    """Strip HTML, apply NFKC unicode normalization, and collapse whitespace.

    Args:
        value: Source string to normalize.

    Returns:
        Cleaned text with markup removed and whitespace reduced to single spaces.

    Raises:
        None.

    Example:
        >>> _clean_text("<p>  Ａcme\\n Tee </p>")
        'Acme Tee'
    """
    parser = _HTMLTextParser()
    parser.feed(value)
    parser.close()
    text = " ".join(parser.parts)
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split())


def _clean_nested(value: Any) -> Any:
    """Normalize strings recursively inside metadata and record fields.

    Args:
        value: Scalar, mapping, or list value from an Example.

    Returns:
        Value with each string cleaned and nested containers preserved.

    Raises:
        None.

    Example:
        >>> _clean_nested({"title": "<b>Ｔee</b>"})
        {'title': 'Tee'}
    """
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, Mapping):
        return {key: _clean_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_nested(item) for item in value]
    return value


def _clean_serialized_json(value: str) -> str:
    """Clean strings inside serialized JSON without corrupting its syntax.

    Args:
        value: JSON text or plain text field.

    Returns:
        Re-serialized cleaned JSON when parsing succeeds, otherwise cleaned text.

    Raises:
        None: Invalid JSON is treated as plain text and validated downstream.

    Example:
        >>> _clean_serialized_json('{"title":"<b>Ｔee</b>"}')
        '{"title": "Tee"}'
    """
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return _clean_text(value)
    return json.dumps(_clean_nested(parsed), ensure_ascii=False)


def _clean_example(example: Example) -> Example:
    """Return a cleaned copy of one validated unified example.

    Args:
        example: Source Example model.

    Returns:
        A new Example with normalized strings in all fields and metadata.

    Raises:
        pydantic.ValidationError: If cleaned fields no longer satisfy Example.

    Example:
        >>> cleaned = _clean_example(example)
    """
    fields = example.model_dump(mode="python")
    cleaned_fields = {key: _clean_nested(value) for key, value in fields.items()}
    cleaned_fields["input"] = _clean_serialized_json(example.input)
    if example.task in ("attribute_extraction", "search_relevance"):
        cleaned_fields["output"] = _clean_serialized_json(example.output)
    else:
        cleaned_fields["output"] = _clean_text(example.output)
    return Example.model_validate(cleaned_fields)


def _task_output_is_valid(example: Example) -> bool:
    """Validate Task A and B output JSON against their Pydantic schemas.

    Args:
        example: Cleaned Example to validate.

    Returns:
        True for valid Task A/B output or tasks without an output schema here.

    Raises:
        None: Schema validation errors are returned as False for row filtering.

    Example:
        >>> _task_output_is_valid(example)
        True
    """
    try:
        if example.task == "attribute_extraction":
            ProductAttributes.model_validate_json(example.output)
        elif example.task == "search_relevance":
            RelevanceLabel.model_validate_json(example.output)
    except ValidationError:
        return False
    return True


def _plain_text(value: Any) -> str:
    """Flatten parsed JSON input values into searchable source text.

    Args:
        value: Parsed JSON scalar or nested container.

    Returns:
        Text containing the original string content without JSON escaping.

    Raises:
        None.

    Example:
        >>> _plain_text({"title": 'Size 42"'})
        'title Size 42"'
    """
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(
            part
            for key, item in value.items()
            for part in (_plain_text(key), _plain_text(item))
            if part
        )
    if isinstance(value, list | tuple):
        return " ".join(part for item in value if (part := _plain_text(item)))
    if value is None:
        return ""
    return str(value)


def _task_a_values_are_grounded(example: Example) -> bool:
    """Check that every non-empty extracted Task A value occurs in its input.

    Semicolon-separated values are checked individually because the source
    adapter preserves multiple annotations in a single schema string field.

    Args:
        example: Task A Example with an already validated output.

    Returns:
        True when every non-null attribute value appears in the input text.

    Raises:
        pydantic.ValidationError: If the output is not a ProductAttributes JSON.

    Example:
        >>> _task_a_values_are_grounded(example)
        True
    """
    attributes = ProductAttributes.model_validate_json(example.output)
    values = [
        attributes.brand,
        attributes.color,
        attributes.material,
        attributes.size,
        attributes.category,
        *attributes.extra.values(),
    ]
    try:
        parsed_input = json.loads(example.input)
    except json.JSONDecodeError:
        input_text = example.input
    else:
        input_text = _plain_text(parsed_input)
    input_text = input_text.casefold()
    for value in values:
        if value is None:
            continue
        for component in value.split(";"):
            normalized_component = component.strip().casefold()
            if normalized_component and normalized_component not in input_text:
                return False
    return True


def _drop_reason(
    example: Example,
    max_system_chars: int,
    max_input_chars: int,
    max_output_chars: int,
) -> DropReason | None:
    """Return the first cleaning rule that rejects an Example, if any.

    Args:
        example: Cleaned Example to inspect.
        max_system_chars: Maximum permitted system-prompt length.
        max_input_chars: Maximum permitted input length.
        max_output_chars: Maximum permitted output length.

    Returns:
        A drop reason, or None when the example passes every rule.

    Raises:
        None.

    Example:
        >>> _drop_reason(example, 2000, 12000, 2000)
        None
    """
    if not example.system or not example.input or not example.output:
        return "empty"
    if (
        len(example.system) > max_system_chars
        or len(example.input) > max_input_chars
        or len(example.output) > max_output_chars
    ):
        return "too_long"
    if not _task_output_is_valid(example):
        return "invalid_task_output"
    if example.task == "attribute_extraction" and not _task_a_values_are_grounded(example):
        return "hallucinated_value"
    return None


def clean_examples(
    examples: Iterable[Example],
    max_system_chars: int,
    max_input_chars: int,
    max_output_chars: int,
) -> tuple[list[Example], dict[str, int]]:
    """Clean rows and count drops by reason.

    Args:
        examples: Validated normalized Example records.
        max_system_chars: Maximum permitted system-prompt length.
        max_input_chars: Maximum permitted input length.
        max_output_chars: Maximum permitted output length.

    Returns:
        Kept cleaned Examples and a count for every drop reason.

    Raises:
        ValueError: If any configured length limit is not a positive integer.
        pydantic.ValidationError: If a cleaned Example becomes invalid.

    Example:
        >>> cleaned, dropped = clean_examples(rows, 2000, 12000, 2000)
    """
    limits = (max_system_chars, max_input_chars, max_output_chars)
    if any(isinstance(limit, bool) or limit < 1 for limit in limits):
        raise ValueError("all max character limits must be positive integers")

    kept: list[Example] = []
    counts: Counter[str] = Counter()
    for example in examples:
        cleaned = _clean_example(example)
        reason = _drop_reason(
            cleaned,
            max_system_chars=max_system_chars,
            max_input_chars=max_input_chars,
            max_output_chars=max_output_chars,
        )
        if reason is None:
            kept.append(cleaned)
        else:
            counts[reason] += 1

    return kept, {reason: counts[reason] for reason in DROP_REASONS}


def clean_file(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    max_system_chars: int,
    max_input_chars: int,
    max_output_chars: int,
) -> dict[str, Any]:
    """Clean a normalized JSONL file and save its row-drop report.

    Args:
        input_path: Existing normalized Example JSONL file.
        output_path: Destination for cleaned Example JSONL records.
        report_path: Destination for the JSON drop-count report.
        max_system_chars: Maximum permitted system-prompt length.
        max_input_chars: Maximum permitted input length.
        max_output_chars: Maximum permitted output length.

    Returns:
        Report with input, kept, dropped, and per-reason counts.

    Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If an input JSONL row is malformed or a length limit is invalid.
        pydantic.ValidationError: If a cleaned Example becomes invalid.

    Example:
        >>> clean_file(input_path, output_path, report_path, 2000, 12000, 2000)
    """
    examples = read_jsonl(input_path)
    cleaned, dropped_by_reason = clean_examples(
        examples,
        max_system_chars=max_system_chars,
        max_input_chars=max_input_chars,
        max_output_chars=max_output_chars,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, cleaned)

    report: dict[str, Any] = {
        "input_rows": len(examples),
        "kept_rows": len(cleaned),
        "dropped_rows": sum(dropped_by_reason.values()),
        "dropped_by_reason": dropped_by_reason,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("clean_complete", **report)
    return report


app = typer.Typer(no_args_is_help=True)


@app.command()
def clean() -> None:
    """Clean the configured normalized JSONL file.

    Args:
        None.

    Returns:
        None.

    Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If the input JSONL or configured length limits are invalid.
        pydantic.ValidationError: If a cleaned Example becomes invalid.

    Example:
        ``python -m shoptune.data.clean``
    """
    config = load_config()
    interim_dir = Path(config.data.interim_dir)
    clean_file(
        input_path=interim_dir / "normalized.jsonl",
        output_path=interim_dir / "cleaned.jsonl",
        report_path=Path(config.data.reports_dir) / "clean_report.json",
        max_system_chars=config.data.max_system_chars,
        max_input_chars=config.data.max_input_chars,
        max_output_chars=config.data.max_output_chars,
    )


if __name__ == "__main__":
    app()

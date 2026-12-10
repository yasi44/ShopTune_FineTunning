"""Read and write validated ShopTune JSONL example records.

Each non-empty line represents one Example from the unified data schema. Both
helpers validate records so downstream steps do not silently consume malformed
or inconsistent rows.

Inputs:
    Filesystem paths and Example models or mappings with example fields.

Outputs:
    Validated records from JSONL files or UTF-8 JSONL files on disk.
"""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shoptune.data.schemas import Example


def read_jsonl(path: str | Path) -> list[Example]:
    """Read JSONL rows and validate each one as an Example.

    Args:
        path: JSONL file to read.

    Returns:
        Validated examples in their original file order.

    Raises:
        OSError: If the file cannot be opened or read.
        ValueError: If a line is invalid JSON or does not match Example.

    Example:
        >>> records = read_jsonl("data/processed/train.jsonl")
    """
    file_path = Path(path)
    examples: list[Example] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{file_path}:{line_number}: line is not valid JSON") from error

            try:
                examples.append(Example.model_validate(row))
            except ValidationError as error:
                raise ValueError(
                    f"{file_path}:{line_number}: row does not match Example"
                ) from error

    return examples


def write_jsonl(
    path: str | Path,
    rows: Iterable[Example | Mapping[str, Any]],
) -> None:
    """Validate and write examples as UTF-8 JSONL.

    All input rows are validated before the output file is opened, so an invalid
    row cannot leave a partially written JSONL file.

    Args:
        path: Destination JSONL file.
        rows: Example models or mappings containing Example fields.

    Returns:
        None.

    Raises:
        OSError: If the destination cannot be opened or written.
        ValueError: If a row does not match Example.

    Example:
        >>> write_jsonl("data/processed/train.jsonl", examples)
    """
    file_path = Path(path)
    examples: list[Example] = []
    for row_number, row in enumerate(rows, start=1):
        try:
            examples.append(Example.model_validate(row))
        except ValidationError as error:
            raise ValueError(f"row {row_number} does not match Example") from error

    with file_path.open("w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            file.write(
                json.dumps(
                    example.model_dump(mode="json"),
                    ensure_ascii=False,
                )
            )
            file.write("\n")

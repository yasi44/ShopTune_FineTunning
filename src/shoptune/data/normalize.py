"""Normalize local ECInstruct, ESCI, and Amazon metadata rows.

The adapters map source-specific columns into ShopTune's canonical Examples
and question-free catalog facts. This module reads only files already present
under the configured raw-data directory; it does not download source data.

Inputs:
    ECInstruct JSONL rows, ESCI parquet tables, and Amazon metadata JSONL rows.

Outputs:
    Validated task Examples in ``data/interim/normalized.jsonl`` and catalog
    fact records in ``data/interim/catalog.jsonl``.
"""

import gzip
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import typer

from shoptune.data.io import write_jsonl
from shoptune.data.prompts import (
    ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    SEARCH_RELEVANCE_SYSTEM_PROMPT,
)
from shoptune.data.schemas import (
    Example,
    ProductAttributes,
    RelevanceCategory,
    RelevanceLabel,
)
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)

ECINSTRUCT_SOURCE = "NingLab/ECInstruct"
ESCI_SOURCE = "amazon-science/esci-data"
AMAZON_METADATA_SOURCE = "McAuley-Lab/Amazon-Reviews-2023"

ESCI_LABELS: dict[str, RelevanceCategory] = {
    "E": "exact",
    "S": "substitute",
    "C": "complement",
    "I": "irrelevant",
}

ATTRIBUTE_ALIASES = {
    "brand": "brand",
    "product brand": "brand",
    "color": "color",
    "colour": "color",
    "material": "material",
    "size": "size",
    "category": "category",
    "product category": "category",
    "main category": "category",
}

ECINSTRUCT_ID_KEYS = {"id", "product id", "product_id", "parent asin", "parent_asin"}
TARGET_ATTRIBUTE_KEYS = {"target attributes", "target attribute"}


def _is_missing(value: Any) -> bool:
    """Return whether a scalar source value represents missing data.

    Args:
        value: Source value to inspect.

    Returns:
        True for None, NaN, or an empty string; otherwise False.

    Raises:
        None.

    Example:
        >>> _is_missing(float("nan"))
        True
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, float) and math.isnan(value)


def _source_text(value: Any) -> str:
    """Convert a scalar or structured source value to displayable text.

    Args:
        value: Value read from a source record.

    Returns:
        A whitespace-trimmed string, or an empty string for missing values.

    Raises:
        None.

    Example:
        >>> _source_text(["red", "blue"])
        'red; blue'
    """
    if _is_missing(value):
        return ""
    if isinstance(value, list | tuple):
        return "; ".join(text for item in value if (text := _source_text(item)))
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _parse_json_object(value: Any, column: str, row_number: int) -> dict[str, Any]:
    """Parse an object-valued ECInstruct column.

    Args:
        value: Object or JSON string from the source column.
        column: Source column name used in any error message.
        row_number: One-based source row number.

    Returns:
        Parsed object fields.

    Raises:
        ValueError: If the column is invalid JSON or does not contain an object.

    Example:
        >>> _parse_json_object('{"title":"shirt"}', "input", 1)
        {'title': 'shirt'}
    """
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"ECInstruct row {row_number}: {column} is not valid JSON") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"ECInstruct row {row_number}: {column} must be a JSON object")
    return parsed


def _parse_attribute_output(value: Any, row_number: int) -> list[dict[str, Any]]:
    """Parse ECInstruct's list of target attribute annotations.

    Args:
        value: JSON string, annotation object, or annotation list.
        row_number: One-based source row number.

    Returns:
        Attribute annotation objects.

    Raises:
        ValueError: If the output is malformed or has an unsupported shape.

    Example:
        >>> _parse_attribute_output('[{"attribute":"color","value":"red"}]', 1)
        [{'attribute': 'color', 'value': 'red'}]
    """
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"ECInstruct row {row_number}: output is not valid JSON") from error
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError(f"ECInstruct row {row_number}: output must be an attribute object or list")
    return parsed


def _attribute_key(attribute: str) -> str:
    """Normalize an ECInstruct attribute name for the output schema.

    Args:
        attribute: Source attribute label.

    Returns:
        Canonical field name or a snake-case extra key.

    Raises:
        None.

    Example:
        >>> _attribute_key("Product Brand")
        'brand'
    """
    normalized = re.sub(r"\s+", " ", attribute.strip().lower())
    return ATTRIBUTE_ALIASES.get(normalized, re.sub(r"\W+", "_", normalized).strip("_"))


def _attribute_value(value: Any) -> str | None:
    """Convert an ECInstruct value into a nullable schema value.

    Args:
        value: Annotated attribute value.

    Returns:
        None for source null markers, otherwise its textual value.

    Raises:
        None.

    Example:
        >>> _attribute_value("None") is None
        True
    """
    text = _source_text(value)
    if not text or text.casefold() in {"none", "null"}:
        return None
    return text


def adapt_ecinstruct_rows(rows: Iterable[Mapping[str, Any]]) -> list[Example]:
    """Adapt ECInstruct attribute rows to complete product-attribute Examples.

    ECInstruct columns ``task``, ``input``, ``output``, and ``split`` map to
    task filtering, product facts, target attribute annotations, and the
    normalized split. Rows for the same product input and split are grouped
    because ECInstruct labels one target attribute per row. Its published
    feature schema has no product ID column; the adapter preserves an ID if
    one appears in the input, otherwise ``meta.product_id`` is None.

    Args:
        rows: ECInstruct source rows.

    Returns:
        One validated Example per grouped product and split.

    Raises:
        ValueError: If an attribute row is malformed.

    Example:
        >>> examples = adapt_ecinstruct_rows([raw_attribute_row])
    """
    groups: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=1):
        if row.get("task") != "Attribute_Value_Extraction":
            continue
        if "input" not in row or "output" not in row or "split" not in row:
            raise ValueError(f"ECInstruct row {row_number}: input, output, and split are required")

        source_input = _parse_json_object(row["input"], "input", row_number)
        product_id_value = next(
            (
                source_input[key]
                for key in source_input
                if key.strip().casefold() in ECINSTRUCT_ID_KEYS
            ),
            row.get("product_id"),
        )
        product_id = _source_text(product_id_value) or None
        product_fields = {
            key: value
            for key, value in source_input.items()
            if key.strip().casefold() not in ECINSTRUCT_ID_KEYS | TARGET_ATTRIBUTE_KEYS
        }
        split = _source_text(row["split"])
        if not split:
            raise ValueError(f"ECInstruct row {row_number}: split cannot be empty")

        group_data = {
            "product": product_fields,
            "product_id": product_id,
            "split": split,
        }
        group_key = json.dumps(group_data, sort_keys=True, ensure_ascii=False)
        group = groups.setdefault(
            group_key,
            {
                "product_fields": product_fields,
                "split": split,
                "product_id": product_id,
                "attributes": {
                    "brand": None,
                    "color": None,
                    "material": None,
                    "size": None,
                    "category": None,
                    "extra": {},
                },
                "seen_attributes": {},
                "source_rows": [],
                "setting": row.get("setting"),
            },
        )
        if group["product_id"] is None and product_id is not None:
            group["product_id"] = product_id
        elif product_id is not None and group["product_id"] != product_id:
            raise ValueError(f"ECInstruct row {row_number}: product ID conflicts within group")
        group["source_rows"].append(row_number)

        for annotation in _parse_attribute_output(row["output"], row_number):
            source_attribute = _source_text(annotation.get("attribute"))
            if not source_attribute:
                raise ValueError(f"ECInstruct row {row_number}: output annotation has no attribute")
            target = _attribute_key(source_attribute)
            value = _attribute_value(annotation.get("value"))
            values = group["seen_attributes"].setdefault(target, [])
            if value is not None and value not in values:
                values.append(value)
            combined_value = "; ".join(values) if values else None
            if target in group["attributes"]:
                group["attributes"][target] = combined_value
            elif combined_value is not None:
                group["attributes"]["extra"][target] = combined_value

    examples: list[Example] = []
    for group_key, group in groups.items():
        attributes = ProductAttributes.model_validate(group["attributes"])
        digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:16]
        examples.append(
            Example(
                id=f"ecinstruct-{digest}",
                task="attribute_extraction",
                system=ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
                input=json.dumps(group["product_fields"], ensure_ascii=False),
                output=attributes.model_dump_json(),
                source=ECINSTRUCT_SOURCE,
                split=group["split"],
                meta={
                    "product_id": group["product_id"],
                    "setting": group["setting"],
                    "source_row_indices": group["source_rows"],
                },
            )
        )
    return examples


def adapt_esci_row(row: Mapping[str, Any], row_number: int) -> Example:
    """Adapt one joined ESCI query-product row to a relevance Example.

    ESCI ``example_id``, ``query``, ``esci_label``, and ``split`` map to the
    Example ID, JSON input, normalized label, and split. The joined product
    columns ``product_title`` and optional ``product_bullet_point`` become the
    model input; ``product_id`` is retained in metadata. ESCI has no human
    reason column, so the schema-required reason is the empty string rather
    than an invented explanation.

    Args:
        row: ESCI example joined to its product row.
        row_number: One-based source row number for error context.

    Returns:
        A validated search-relevance Example.

    Raises:
        ValueError: If the label or required query/product fields are invalid.

    Example:
        >>> example = adapt_esci_row(merged_esci_row, 1)
    """
    query = _source_text(row.get("query"))
    product_title = _source_text(row.get("product_title"))
    if not query or not product_title:
        raise ValueError(f"ESCI row {row_number}: query and matched product_title are required")

    source_label = _source_text(row.get("esci_label")).upper()
    try:
        label = ESCI_LABELS[source_label]
    except KeyError as error:
        raise ValueError(
            f"ESCI row {row_number}: unsupported esci_label {source_label!r}"
        ) from error

    input_fields = {"query": query, "product_title": product_title}
    bullet_points = _source_text(row.get("product_bullet_point"))
    if bullet_points:
        input_fields["product_bullet_point"] = bullet_points

    output = RelevanceLabel(label=label, reason="").model_dump_json()
    product_id = _source_text(row.get("product_id"))
    example_id = _source_text(row.get("example_id"))
    split = _source_text(row.get("split"))
    if not example_id or not split:
        raise ValueError(f"ESCI row {row_number}: example_id and split are required")

    return Example(
        id=f"esci-{example_id}",
        task="search_relevance",
        system=SEARCH_RELEVANCE_SYSTEM_PROMPT,
        input=json.dumps(input_fields, ensure_ascii=False),
        output=output,
        source=ESCI_SOURCE,
        split=split,
        meta={
            "product_id": product_id or None,
            "query_id": _source_text(row.get("query_id")) or None,
            "product_locale": _source_text(row.get("product_locale")) or None,
        },
    )


def adapt_amazon_metadata_row(row: Mapping[str, Any], row_number: int) -> dict[str, str]:
    """Adapt one Amazon metadata row into a question-free catalog fact block.

    Source columns ``parent_asin``, ``title``, ``subtitle``, ``main_category``,
    ``categories``, ``store``, ``price``, ``features``, ``description``, and
    ``details`` map to the original product ID and a readable facts block.
    Images, videos, and review aggregates are excluded because they are not
    text product facts for grounded question answering.

    Args:
        row: Amazon metadata source record.
        row_number: One-based source row number for error context.

    Returns:
        A dictionary containing product_id, facts, and source.

    Raises:
        ValueError: If the record has no product ID or usable product facts.

    Example:
        >>> catalog_row = adapt_amazon_metadata_row(raw_metadata_row, 1)
    """
    product_id = _source_text(row.get("parent_asin"))
    if not product_id:
        raise ValueError(f"Amazon metadata row {row_number}: parent_asin is required")

    fact_fields = (
        ("Title", "title"),
        ("Subtitle", "subtitle"),
        ("Main category", "main_category"),
        ("Categories", "categories"),
        ("Store", "store"),
        ("Price", "price"),
        ("Features", "features"),
        ("Description", "description"),
        ("Details", "details"),
    )
    facts = [
        f"{label}: {value}"
        for label, column in fact_fields
        if (value := _source_text(row.get(column)))
        and value.casefold() not in {"none", "null", "nan"}
    ]
    if not facts:
        raise ValueError(f"Amazon metadata row {row_number}: no product facts found")

    return {
        "product_id": product_id,
        "facts": "\n".join(facts),
        "source": AMAZON_METADATA_SOURCE,
    }


def _read_jsonl_files(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Read plain or gzip-compressed JSONL source files with line context.

    Args:
        paths: Source files to read.

    Returns:
        Parsed object rows in file and line order.

    Raises:
        OSError: If a source file cannot be read.
        ValueError: If a line is malformed JSON or is not an object.

    Example:
        >>> rows = _read_jsonl_files([Path("source.jsonl")])
    """
    rows: list[dict[str, Any]] = []
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
                rows.append(row)
    return rows


def _write_catalog_jsonl(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    """Write catalog records as UTF-8 JSONL.

    Args:
        path: Destination catalog JSONL file.
        rows: Product fact records from the metadata adapter.

    Returns:
        None.

    Raises:
        OSError: If the output file cannot be written.

    Example:
        >>> _write_catalog_jsonl(Path("catalog.jsonl"), catalog_rows)
    """
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def normalize_sources(raw_dir: Path, interim_dir: Path) -> tuple[Path, Path]:
    """Normalize all three local sources into examples and catalog fact blocks.

    Expected inputs are ECInstruct JSONL files under ``ecinstruct/``, the
    examples and products Parquet files under ``esci/``, and Amazon metadata
    JSONL/JSONL.GZ files under ``amazon_reviews_2023/``. Missing sources are
    reported instead of silently producing partial outputs.

    Args:
        raw_dir: Root directory containing source-specific raw data.
        interim_dir: Destination for normalized JSONL outputs.

    Returns:
        Paths to ``normalized.jsonl`` and ``catalog.jsonl``.

    Raises:
        FileNotFoundError: If a required source file is missing.
        ValueError: If source rows cannot be adapted or joined correctly.
        OSError: If inputs cannot be read or outputs cannot be written.

    Example:
        >>> normalize_sources(Path("data/raw"), Path("data/interim"))
    """
    ecinstruct_files = sorted((raw_dir / "ecinstruct").glob("*.jsonl"))
    esci_dir = raw_dir / "esci"
    esci_examples_path = esci_dir / "shopping_queries_dataset_examples.parquet"
    esci_products_path = esci_dir / "shopping_queries_dataset_products.parquet"
    amazon_files = sorted(
        path
        for pattern in ("*.jsonl", "*.jsonl.gz")
        for path in (raw_dir / "amazon_reviews_2023").rglob(pattern)
    )

    missing_sources: list[str] = []
    if not ecinstruct_files:
        missing_sources.append("data/raw/ecinstruct/*.jsonl")
    if not esci_examples_path.is_file() or not esci_products_path.is_file():
        missing_sources.append("ESCI examples and products Parquet files in data/raw/esci/")
    if not amazon_files:
        missing_sources.append("data/raw/amazon_reviews_2023/**/*.jsonl[.gz]")
    if missing_sources:
        required = "\n".join(f"- {source}" for source in missing_sources)
        raise FileNotFoundError(f"Required raw sources are missing:\n{required}")

    ecinstruct_rows = _read_jsonl_files(ecinstruct_files)
    task_a_examples = adapt_ecinstruct_rows(ecinstruct_rows)

    esci_examples = pd.read_parquet(esci_examples_path)
    esci_products = pd.read_parquet(esci_products_path)
    joined_esci = esci_examples.merge(
        esci_products,
        on=["product_id", "product_locale"],
        how="left",
        validate="many_to_one",
    )
    missing_titles = joined_esci["product_title"].isna()
    if missing_titles.any():
        LOGGER.warning(
            "esci_products_missing",
            unmatched_rows=int(missing_titles.sum()),
            total_rows=len(joined_esci),
        )
    matched_esci = joined_esci.loc[~missing_titles]
    if matched_esci.empty:
        raise ValueError(
            "No ESCI examples matched product rows. Use paired examples/products samples "
            "or download the full product table."
        )
    task_b_examples = [
        adapt_esci_row(row, row_number)
        for row_number, row in enumerate(
            matched_esci.to_dict(orient="records"),
            start=1,
        )
    ]

    amazon_rows = _read_jsonl_files(amazon_files)
    catalog_rows = [
        adapt_amazon_metadata_row(row, row_number)
        for row_number, row in enumerate(amazon_rows, start=1)
    ]

    interim_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = interim_dir / "normalized.jsonl"
    catalog_path = interim_dir / "catalog.jsonl"
    examples = [*task_a_examples, *task_b_examples]
    write_jsonl(normalized_path, examples)
    _write_catalog_jsonl(catalog_path, catalog_rows)

    for source, task, count in (
        (ECINSTRUCT_SOURCE, "attribute_extraction", len(task_a_examples)),
        (ESCI_SOURCE, "search_relevance", len(task_b_examples)),
        (AMAZON_METADATA_SOURCE, "catalog_facts", len(catalog_rows)),
    ):
        LOGGER.info(
            "normalized_row_count",
            source=source,
            task=task,
            row_count=count,
        )

    return normalized_path, catalog_path


app = typer.Typer(no_args_is_help=True)


@app.command()
def normalize() -> None:
    """Normalize configured local raw sources into interim JSONL files.

    Args:
        None.

    Returns:
        None.

    Raises:
        FileNotFoundError: If any required local source files are missing.
        ValueError: If source rows are invalid or cannot be joined.
        OSError: If reading or writing files fails.

    Example:
        ``python -m shoptune.data.normalize``
    """
    config = load_config()
    normalized_path, catalog_path = normalize_sources(
        raw_dir=Path(config.data.raw_dir),
        interim_dir=Path(config.data.interim_dir),
    )
    LOGGER.info(
        "normalization_complete",
        normalized_path=str(normalized_path),
        catalog_path=str(catalog_path),
    )


if __name__ == "__main__":
    app()

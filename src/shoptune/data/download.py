"""Download ShopTune's raw data sources into source-specific directories.

ESCI is fetched from its official GitHub repository. ECInstruct and Amazon
product metadata are fetched from Hugging Face and exported as JSONL. Smoke
mode streams a configured number of relevant rows; full mode fetches all rows.

Inputs:
    A mode selected from Hydra's ``mode`` config group.

Outputs:
    Raw source files and SHA256/provenance manifests under ``data/raw/``.
"""

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.request import urlopen

import pandas as pd
import typer
from datasets import load_dataset

from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

SOURCE_NAME = "esci"
SOURCE_URL = "https://github.com/amazon-science/esci-data"
SOURCE_LICENSE = "Apache-2.0"
ECINSTRUCT_NAME = "ecinstruct"
ECINSTRUCT_ID = "NingLab/ECInstruct"
ECINSTRUCT_URL = f"https://huggingface.co/datasets/{ECINSTRUCT_ID}"
ECINSTRUCT_LICENSE = (
    "CC-BY-4.0 dataset card; source/subset licensing may differ and requires verification"
)
AMAZON_NAME = "amazon_reviews_2023"
AMAZON_ID = "McAuley-Lab/Amazon-Reviews-2023"
AMAZON_URL = f"https://huggingface.co/datasets/{AMAZON_ID}"
AMAZON_LICENSE = "Not specified by the dataset card"
ECINSTRUCT_ATTRIBUTE_TASK = "Attribute_Value_Extraction"
LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class SourceFile:
    """Describe one downloadable file in the official ESCI repository.

    Args:
        filename: Local filename for the file.
        url: Direct URL for the original source file.
        file_format: Reader and writer format, either parquet or csv.

    Returns:
        A source file description.

    Raises:
        None.

    Example:
        See ``SOURCE_FILES`` below.
    """

    filename: str
    url: str
    file_format: Literal["parquet", "csv"]


SOURCE_FILES = (
    SourceFile(
        filename="shopping_queries_dataset_examples.parquet",
        url=(
            "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
            "shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
        ),
        file_format="parquet",
    ),
    SourceFile(
        filename="shopping_queries_dataset_products.parquet",
        url=(
            "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
            "shopping_queries_dataset/shopping_queries_dataset_products.parquet"
        ),
        file_format="parquet",
    ),
    SourceFile(
        filename="shopping_queries_dataset_sources.csv",
        url=(
            "https://raw.githubusercontent.com/amazon-science/esci-data/main/"
            "shopping_queries_dataset/shopping_queries_dataset_sources.csv"
        ),
        file_format="csv",
    ),
)


def _sha256_file(path: Path) -> str:
    """Calculate a file's SHA256 checksum without loading it all into memory.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA256 digest.

    Raises:
        OSError: If the file cannot be read.

    Example:
        >>> len(_sha256_file(Path("SOURCE.json")))
        64
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_full_file(url: str, destination: Path) -> None:
    """Download an original source file to a destination atomically.

    Args:
        url: Direct source-file URL.
        destination: Target file path.

    Returns:
        None.

    Raises:
        OSError: If the request or local file operation fails.
        urllib.error.URLError: If the remote file cannot be fetched.

    Example:
        >>> _download_full_file("https://example.test/data.csv", Path("data.csv"))
    """
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".download",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, temporary_file)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _write_sample_file(
    source_file: SourceFile,
    destination: Path,
    sample_size: int,
    matching_products: set[tuple[str, str]] | None = None,
) -> int:
    """Stream a bounded number of source rows and save them in the same format.

    Args:
        source_file: File metadata used to choose the streaming reader.
        destination: Local path for the sampled file.
        sample_size: Maximum number of rows to save.
        matching_products: Optional product ID/locale pairs required by sampled ESCI examples.

    Returns:
        Number of rows written.

    Raises:
        ValueError: If the source file contains no records.
        ValueError: If required product pairs are not present in the source.
        OSError: If the sample cannot be written.

    Example:
        >>> _write_sample_file(source, Path("sample.parquet"), sample_size=10)
        10
    """
    dataset = load_dataset(
        source_file.file_format,
        data_files={"train": source_file.url},
        split="train",
        streaming=True,
    )
    if matching_products is None:
        rows = list(dataset.take(sample_size))
    else:
        rows = []
        for row in dataset:
            product_id = row.get("product_id")
            product_locale = row.get("product_locale")
            if pd.isna(product_id) or pd.isna(product_locale):
                continue
            product_key = (str(product_id), str(product_locale))
            if product_key in matching_products:
                rows.append(row)
                matching_products.remove(product_key)
                if not matching_products:
                    break

        if matching_products:
            raise ValueError(
                f"Could not find {len(matching_products)} sampled ESCI products "
                f"in {source_file.url}"
            )

    if not rows:
        raise ValueError(f"No records found in {source_file.url}")

    frame = pd.DataFrame.from_records(rows)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".sample",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        if source_file.file_format == "parquet":
            frame.to_parquet(temporary_path, index=False, engine="pyarrow")
        else:
            frame.to_csv(temporary_path, index=False)
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return len(rows)


def _write_manifest(
    output_dir: Path,
    file_records: Iterable[dict[str, str | int]],
    sample_size: int | None,
    source_name: str = SOURCE_NAME,
    source_url: str = SOURCE_URL,
    source_license: str = SOURCE_LICENSE,
    selection: str | None = None,
) -> Path:
    """Write source provenance and checksums for downloaded files.

    Args:
        output_dir: Directory containing the source files.
        file_records: Per-file URLs, paths, checksums, and optional row counts.
        sample_size: Configured smoke sample size, or None for complete files.
        source_name: Stable source name used in the manifest.
        source_url: Public landing page or source repository URL.
        source_license: License statement recorded for the source.
        selection: Optional filter or subset used to create the downloaded files.

    Returns:
        Path to the generated SOURCE.json manifest.

    Raises:
        OSError: If the manifest cannot be written.

    Example:
        >>> _write_manifest(Path("data/raw/esci"), [], sample_size=500)
    """
    manifest_path = output_dir / "SOURCE.json"
    manifest = {
        "source": source_name,
        "url": source_url,
        "license": source_license,
        "download_date": datetime.now(UTC).isoformat(),
        "sample_size": sample_size,
        "files": list(file_records),
    }
    if selection is not None:
        manifest["selection"] = selection
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _write_hugging_face_jsonl(
    dataset_id: str,
    dataset_config: str | None,
    output_dir: Path,
    sample_size: int | None,
    row_filter: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[dict[str, str | int]]:
    """Stream Hugging Face dataset splits to JSONL and return checksum records.

    Args:
        dataset_id: Hugging Face dataset repository ID.
        dataset_config: Optional dataset configuration name.
        output_dir: Directory receiving one JSONL file per source split.
        sample_size: Maximum matching rows per split, or None for all rows.
        row_filter: Optional predicate selecting relevant source records.

    Returns:
        File manifest records containing paths, URLs, checksums, and row counts.

    Raises:
        ValueError: If sample_size is not positive or no rows match the selection.
        OSError: If a destination file cannot be written.
        Exception: If the Hugging Face dataset cannot be loaded or iterated.

    Example:
        >>> _write_hugging_face_jsonl(
        ...     "NingLab/ECInstruct", None, Path("data/raw/ecinstruct"), 500
        ... )
    """
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be positive or None")

    output_dir.mkdir(parents=True, exist_ok=True)
    if dataset_config is None:
        dataset = load_dataset(dataset_id, streaming=sample_size is not None)
    else:
        dataset = load_dataset(
            dataset_id,
            dataset_config,
            streaming=sample_size is not None,
        )

    dataset_url = f"https://huggingface.co/datasets/{dataset_id}"
    if dataset_config is not None:
        dataset_url = f"{dataset_url}?config={dataset_config}"

    file_records: list[dict[str, str | int]] = []
    for split, rows in dataset.items():
        destination = output_dir / f"{split}.jsonl"
        temporary_path: Path | None = None
        row_count = 0
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=output_dir,
                prefix=f".{destination.name}.",
                suffix=".download",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                for source_row in rows:
                    row = dict(source_row)
                    if row_filter is not None and not row_filter(row):
                        continue

                    temporary_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    row_count += 1
                    if sample_size is not None and row_count >= sample_size:
                        break

            if row_count:
                temporary_path.replace(destination)
                file_records.append(
                    {
                        "path": destination.name,
                        "url": dataset_url,
                        "sha256": _sha256_file(destination),
                        "rows": row_count,
                    }
                )
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    if not file_records:
        raise ValueError(f"No records matched the selection from {dataset_id}")
    return file_records


def _is_ecinstruct_attribute_row(row: Mapping[str, Any]) -> bool:
    """Select the ECInstruct task required to build Task A examples.

    Args:
        row: Raw ECInstruct record.

    Returns:
        True when the record is an attribute-value extraction example.

    Raises:
        None.

    Example:
        >>> _is_ecinstruct_attribute_row({"task": "Attribute_Value_Extraction"})
        True
    """
    return row.get("task") == ECINSTRUCT_ATTRIBUTE_TASK


def download_ecinstruct(output_dir: Path, sample_size: int | None = None) -> Path:
    """Download only ECInstruct attribute-extraction rows as JSONL.

    Args:
        output_dir: Destination directory, normally ``data/raw/ecinstruct``.
        sample_size: Maximum matching rows per split, or None for all matching rows.

    Returns:
        Path to the generated SOURCE.json manifest.

    Raises:
        ValueError: If sample_size is not positive or the selection has no rows.
        OSError: If source files or the manifest cannot be written.
        Exception: If the Hugging Face dataset cannot be loaded or iterated.

    Example:
        >>> download_ecinstruct(Path("data/raw/ecinstruct"), sample_size=500)
    """
    file_records = _write_hugging_face_jsonl(
        dataset_id=ECINSTRUCT_ID,
        dataset_config=None,
        output_dir=output_dir,
        sample_size=sample_size,
        row_filter=_is_ecinstruct_attribute_row,
    )
    return _write_manifest(
        output_dir,
        file_records,
        sample_size,
        source_name=ECINSTRUCT_NAME,
        source_url=ECINSTRUCT_URL,
        source_license=ECINSTRUCT_LICENSE,
        selection=f"task == {ECINSTRUCT_ATTRIBUTE_TASK}",
    )


def download_amazon_metadata(
    output_dir: Path,
    category: str,
    sample_size: int | None = None,
) -> Path:
    """Download one Amazon product-metadata category as JSONL.

    Args:
        output_dir: Destination directory for this category.
        category: Amazon metadata category name, such as ``All_Beauty``.
        sample_size: Maximum rows per split, or None for the full category.

    Returns:
        Path to the generated SOURCE.json manifest.

    Raises:
        ValueError: If category or sample_size is invalid or no rows are returned.
        OSError: If source files or the manifest cannot be written.
        Exception: If the Hugging Face dataset cannot be loaded or iterated.

    Example:
        >>> download_amazon_metadata(
        ...     Path("data/raw/amazon_reviews_2023/All_Beauty"),
        ...     "All_Beauty",
        ...     sample_size=500,
        ... )
    """
    if not re.fullmatch(r"[A-Za-z0-9_]+", category):
        raise ValueError("category must contain only letters, numbers, and underscores")

    dataset_config = f"raw_meta_{category}"
    file_records = _write_hugging_face_jsonl(
        dataset_id=AMAZON_ID,
        dataset_config=dataset_config,
        output_dir=output_dir,
        sample_size=sample_size,
    )
    return _write_manifest(
        output_dir,
        file_records,
        sample_size,
        source_name=f"{AMAZON_NAME}:{category}",
        source_url=AMAZON_URL,
        source_license=AMAZON_LICENSE,
        selection=f"config == {dataset_config}",
    )


def download_esci(output_dir: Path, sample_size: int | None = None) -> Path:
    """Download ESCI files and write their provenance manifest.

    Args:
        output_dir: Destination directory, normally ``data/raw/esci``.
        sample_size: Maximum rows per file; None means download original files.

    Returns:
        Path to the generated SOURCE.json manifest.

    Raises:
        ValueError: If the requested sample size is not positive.
        OSError: If a file or manifest cannot be written.
        urllib.error.URLError: If a full source file cannot be downloaded.

    Example:
        >>> download_esci(Path("data/raw/esci"), sample_size=500)
    """
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be positive or None")

    output_dir.mkdir(parents=True, exist_ok=True)
    file_records: list[dict[str, str | int]] = []
    sample_product_keys: set[tuple[str, str]] | None = None
    for source_file in SOURCE_FILES:
        destination = output_dir / source_file.filename
        if sample_size is None:
            _download_full_file(source_file.url, destination)
        else:
            matching_products = None
            if source_file.filename == "shopping_queries_dataset_products.parquet":
                if sample_product_keys is None:
                    raise ValueError("ESCI examples must be sampled before product rows")
                matching_products = sample_product_keys

            row_count = _write_sample_file(
                source_file,
                destination,
                sample_size,
                matching_products=matching_products,
            )
            if source_file.filename == "shopping_queries_dataset_examples.parquet":
                sample_examples = pd.read_parquet(destination)
                sample_product_keys = {
                    (str(product_id), str(product_locale))
                    for product_id, product_locale in zip(
                        sample_examples["product_id"],
                        sample_examples["product_locale"],
                        strict=True,
                    )
                    if not pd.isna(product_id) and not pd.isna(product_locale)
                }
                if not sample_product_keys:
                    raise ValueError("Sampled ESCI examples have no product ID/locale pairs")
            file_records.append(
                {
                    "path": source_file.filename,
                    "url": source_file.url,
                    "sha256": _sha256_file(destination),
                    "rows": row_count,
                }
            )
            continue

        file_records.append(
            {
                "path": source_file.filename,
                "url": source_file.url,
                "sha256": _sha256_file(destination),
            }
        )

    return _write_manifest(output_dir, file_records, sample_size)


app = typer.Typer(no_args_is_help=True)


@app.command()
def download(
    mode: Annotated[
        str | None,
        typer.Option(help="Override the configured mode: smoke or full."),
    ] = None,
) -> None:
    """Download all configured sources using the current Hydra mode.

    Args:
        mode: Optional Hydra mode override selecting smoke or full downloads.

    Returns:
        None.

    Raises:
        typer.BadParameter: If the selected mode is unsupported.
        ValueError: If the Hydra sample size or category configuration is invalid.
        OSError: If a source file cannot be downloaded or written.
        urllib.error.URLError: If a full source file cannot be fetched.

    Example:
        ``python -m shoptune.data.download`` uses the current mode.
    """
    if mode is not None and mode not in ("smoke", "full"):
        raise typer.BadParameter("mode must be 'smoke' or 'full'")

    overrides = [f"mode={mode}"] if mode is not None else None
    config = load_config(overrides)
    configured_mode = config.mode.name
    if configured_mode not in ("smoke", "full"):
        raise ValueError(f"unsupported configured mode: {configured_mode}")
    sample_size = config.data.download_sample_size
    if sample_size is not None and (
        not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 1
    ):
        raise ValueError("data.download_sample_size must be a positive integer or null")

    raw_dir = Path(config.data.raw_dir)
    esci_manifest = download_esci(raw_dir / SOURCE_NAME, sample_size=sample_size)
    LOGGER.info(
        "source_download_complete",
        source=SOURCE_NAME,
        manifest=str(esci_manifest),
        sample_size=sample_size,
    )
    ecinstruct_manifest = download_ecinstruct(
        raw_dir / ECINSTRUCT_NAME,
        sample_size=sample_size,
    )
    LOGGER.info(
        "source_download_complete",
        source=ECINSTRUCT_NAME,
        manifest=str(ecinstruct_manifest),
        sample_size=sample_size,
    )

    categories = list(config.data.amazon_metadata_categories)
    if not categories:
        raise ValueError("data.amazon_metadata_categories must contain at least one category")
    for category in categories:
        if not isinstance(category, str):
            raise ValueError("data.amazon_metadata_categories entries must be strings")
        category_dir = raw_dir / AMAZON_NAME / category
        manifest_path = download_amazon_metadata(
            category_dir,
            category=category,
            sample_size=sample_size,
        )
        LOGGER.info(
            "source_download_complete",
            source=f"{AMAZON_NAME}:{category}",
            manifest=str(manifest_path),
            sample_size=sample_size,
        )


if __name__ == "__main__":
    app()

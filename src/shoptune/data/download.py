"""Download the verified-license ESCI source into the raw data directory.

The Amazon Shopping Queries Dataset is fetched from the official
``amazon-science/esci-data`` repository. Smoke mode streams a configured number
of rows from each remote file; full mode stores each original source file.

Inputs:
    A mode selected from Hydra's ``mode`` config group.

Outputs:
    Source files and a SHA256/license manifest under ``data/raw/esci/``.
"""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

import pandas as pd
import typer
from datasets import load_dataset

from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

SOURCE_NAME = "esci"
SOURCE_URL = "https://github.com/amazon-science/esci-data"
SOURCE_LICENSE = "Apache-2.0"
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
) -> int:
    """Stream a bounded number of source rows and save them in the same format.

    Args:
        source_file: File metadata used to choose the streaming reader.
        destination: Local path for the sampled file.
        sample_size: Maximum number of rows to save.

    Returns:
        Number of rows written.

    Raises:
        ValueError: If the source file contains no records.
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
    rows = list(dataset.take(sample_size))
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
) -> Path:
    """Write source provenance and checksums for downloaded files.

    Args:
        output_dir: Directory containing the source files.
        file_records: Per-file URLs, paths, checksums, and optional row counts.
        sample_size: Configured smoke sample size, or None for complete files.

    Returns:
        Path to the generated SOURCE.json manifest.

    Raises:
        OSError: If the manifest cannot be written.

    Example:
        >>> _write_manifest(Path("data/raw/esci"), [], sample_size=500)
    """
    manifest_path = output_dir / "SOURCE.json"
    manifest = {
        "source": SOURCE_NAME,
        "url": SOURCE_URL,
        "license": SOURCE_LICENSE,
        "download_date": datetime.now(UTC).isoformat(),
        "sample_size": sample_size,
        "files": list(file_records),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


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
    for source_file in SOURCE_FILES:
        destination = output_dir / source_file.filename
        if sample_size is None:
            _download_full_file(source_file.url, destination)
        else:
            row_count = _write_sample_file(source_file, destination, sample_size)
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
    mode: str = typer.Option("smoke", help="Configuration mode: smoke or full."),
) -> None:
    """Download the licensed ESCI source using the selected Hydra mode.

    Args:
        mode: Hydra mode selecting the sample size or full source download.

    Returns:
        None.

    Raises:
        typer.BadParameter: If the selected mode is unsupported.
        ValueError: If the Hydra sample size is invalid.
        OSError: If a source file cannot be downloaded or written.
        urllib.error.URLError: If a full source file cannot be fetched.

    Example:
        ``python -m shoptune.data.download --mode smoke``
    """
    if mode not in ("smoke", "full"):
        raise typer.BadParameter("mode must be 'smoke' or 'full'")

    config = load_config([f"mode={mode}"])
    sample_size = config.data.download_sample_size
    if sample_size is not None and (
        not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size < 1
    ):
        raise ValueError("data.download_sample_size must be a positive integer or null")

    output_dir = Path(config.data.raw_dir) / SOURCE_NAME
    manifest_path = download_esci(output_dir, sample_size=sample_size)
    LOGGER.info(
        "esci_download_complete",
        output_dir=str(output_dir),
        manifest=str(manifest_path),
        sample_size=sample_size,
    )


if __name__ == "__main__":
    app()

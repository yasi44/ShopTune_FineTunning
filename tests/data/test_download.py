"""Tests for the ESCI raw-data downloader.

Inputs:
    Mocked streaming records and temporary output directories.

Outputs:
    Assertions verifying sampling, provenance checksums, and Hydra sample sizes.
"""

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from omegaconf import DictConfig

from shoptune.data import download
from shoptune.utils.config import load_config


class FakeStreamingDataset:
    """Provide deterministic rows to exercise smoke sampling without network I/O.

    Args:
        rows: Records exposed through the fake streaming dataset.

    Returns:
        A test double supporting the ``take`` operation.

    Raises:
        None.

    Example:
        >>> FakeStreamingDataset([{"id": 1}]).take(1)
        [{'id': 1}]
    """

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        """Store sample rows for the test double.

        Args:
            rows: Rows to return from ``take``.

        Returns:
            None.

        Raises:
            None.

        Example:
            See ``test_smoke_download_writes_samples_and_manifest``.
        """
        self.rows = rows

    def take(self, count: int) -> list[dict[str, Any]]:
        """Return at most the requested number of rows.

        Args:
            count: Maximum rows requested by the downloader.

        Returns:
            The first ``count`` rows.

        Raises:
            None.

        Example:
            >>> FakeStreamingDataset([{"id": 1}]).take(1)
            [{'id': 1}]
        """
        return self.rows[:count]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate all rows so product samples can match sampled examples.

        Args:
            None.

        Returns:
            An iterator over the stored source rows.

        Raises:
            None.

        Example:
            See ``test_smoke_download_writes_sampled_files_and_checksums``.
        """
        return iter(self.rows)


def test_smoke_download_writes_sampled_files_and_checksums(tmp_path, monkeypatch):
    """Limit each source file to the configured count and record its digest.

    Args:
        tmp_path: pytest temporary directory for the raw source files.
        monkeypatch: pytest fixture for replacing the remote streaming loader.

    Returns:
        None.

    Raises:
        AssertionError: If output samples or manifest data are incorrect.

    Example:
        See test implementation.
    """

    def fake_load_dataset(
        file_format: str,
        *,
        data_files: dict[str, str],
        split: str,
        streaming: bool,
    ) -> FakeStreamingDataset:
        """Return format-specific test records instead of accessing the network.

        Args:
            file_format: Requested source format.
            data_files: Split-to-URL mapping supplied by the downloader.
            split: Dataset split requested by the downloader.
            streaming: Whether the loader requested streaming mode.

        Returns:
            Fake rows for the requested source file.

        Raises:
            AssertionError: If the downloader uses an unexpected loader option.

        Example:
            See test implementation.
        """
        assert split == "train"
        assert streaming is True
        url = data_files["train"]
        if url.endswith("shopping_queries_dataset_examples.parquet"):
            rows = [
                {
                    "row": index,
                    "product_id": f"product-{index}",
                    "product_locale": "us",
                }
                for index in range(5)
            ]
        elif url.endswith("shopping_queries_dataset_products.parquet"):
            rows = [
                {
                    "row": index,
                    "product_id": f"product-{index}",
                    "product_locale": "us",
                    "product_title": f"Product {index}",
                }
                for index in range(5)
            ]
        else:
            rows = [{"row": index, "source": file_format} for index in range(5)]
        if url.endswith(".csv"):
            rows = [{"row": index, "source": "csv"} for index in range(5)]
        return FakeStreamingDataset(rows)

    monkeypatch.setattr(download, "load_dataset", fake_load_dataset)
    output_dir = tmp_path / "esci"
    manifest_path = download.download_esci(output_dir, sample_size=2)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["license"] == "Apache-2.0"
    assert manifest["sample_size"] == 2
    assert len(manifest["files"]) == 3

    for file_record in manifest["files"]:
        output_path = output_dir / file_record["path"]
        assert hashlib.sha256(output_path.read_bytes()).hexdigest() == file_record["sha256"]
        if output_path.suffix == ".parquet":
            assert len(pd.read_parquet(output_path)) == 2
        else:
            assert len(pd.read_csv(output_path)) == 2


def test_smoke_and_full_modes_select_configured_sample_sizes():
    """Verify smoke samples are limited and full mode requests complete files.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If Hydra modes do not resolve the expected sample size.

    Example:
        See test implementation.
    """
    smoke_config = load_config(["mode=smoke"])
    full_config = load_config(["mode=full"])

    assert smoke_config.data.download_sample_size == 500
    assert full_config.data.download_sample_size is None
    assert list(smoke_config.data.amazon_metadata_categories) == ["All_Beauty"]
    assert list(full_config.data.amazon_metadata_categories) == ["All_Beauty"]


def test_download_uses_configured_mode_unless_explicitly_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use Hydra's active mode by default and retain the explicit CLI override.

    Args:
        monkeypatch: Fixture for replacing config and network download functions.

    Returns:
        None.

    Raises:
        AssertionError: If mode selection does not reach the download helpers.

    Example:
        See test implementation.
    """
    configured_full = load_config(["mode=full"])
    configured_smoke = load_config(["mode=smoke"])
    config_overrides: list[Sequence[str] | None] = []
    sample_sizes: list[int | None] = []

    def fake_load_config(overrides: Sequence[str] | None = None) -> DictConfig:
        config_overrides.append(overrides)
        return configured_full if overrides is None else configured_smoke

    def fake_download(
        output_dir: Path,
        sample_size: int | None = None,
    ) -> Path:
        sample_sizes.append(sample_size)
        return output_dir / "SOURCE.json"

    def fake_download_amazon(
        output_dir: Path,
        category: str,
        sample_size: int | None = None,
    ) -> Path:
        del category
        sample_sizes.append(sample_size)
        return output_dir / "SOURCE.json"

    monkeypatch.setattr(download, "load_config", fake_load_config)
    monkeypatch.setattr(download, "download_esci", fake_download)
    monkeypatch.setattr(download, "download_ecinstruct", fake_download)
    monkeypatch.setattr(download, "download_amazon_metadata", fake_download_amazon)

    download.download()
    download.download(mode="smoke")

    assert config_overrides == [None, ["mode=smoke"]]
    assert sample_sizes == [None, None, None, 500, 500, 500]


def test_hugging_face_downloaders_filter_and_export_smoke_jsonl(tmp_path, monkeypatch):
    """Export filtered ECInstruct and category metadata with checksums.

    Args:
        tmp_path: pytest fixture for isolated source directories.
        monkeypatch: pytest fixture for replacing Hugging Face access.

    Returns:
        None.

    Raises:
        AssertionError: If source selection, JSONL output, or manifests are wrong.

    Example:
        See test implementation.
    """
    calls: list[tuple[str, str | None, bool]] = []

    def fake_load_dataset(
        dataset_id: str,
        dataset_config: str | None = None,
        *,
        streaming: bool,
    ) -> dict[str, FakeStreamingDataset]:
        """Return source-shaped streaming rows without accessing the network.

        Args:
            dataset_id: Hugging Face dataset repository ID.
            dataset_config: Optional dataset config supplied by the downloader.
            streaming: Whether the downloader requested streaming mode.

        Returns:
            A fake split-to-rows mapping.

        Raises:
            AssertionError: If an unexpected repository is requested.

        Example:
            See test implementation.
        """
        calls.append((dataset_id, dataset_config, streaming))
        if dataset_id == download.ECINSTRUCT_ID:
            return {
                "train": FakeStreamingDataset(
                    [
                        {"task": "Multiclass_Product_Classification", "input": "skip"},
                        {"task": "Attribute_Value_Extraction", "input": "keep"},
                        {"task": "Attribute_Value_Extraction", "input": "sample_limit"},
                    ]
                )
            }
        if dataset_id == download.AMAZON_ID:
            return {
                "full": FakeStreamingDataset(
                    [
                        {"parent_asin": "asin-1", "title": "Product one"},
                        {"parent_asin": "asin-2", "title": "Product two"},
                    ]
                )
            }
        raise AssertionError(f"Unexpected dataset: {dataset_id}")

    monkeypatch.setattr(download, "load_dataset", fake_load_dataset)
    ecinstruct_dir = tmp_path / "ecinstruct"
    amazon_dir = tmp_path / "amazon" / "All_Beauty"
    ecinstruct_manifest_path = download.download_ecinstruct(ecinstruct_dir, sample_size=1)
    amazon_manifest_path = download.download_amazon_metadata(
        amazon_dir,
        category="All_Beauty",
        sample_size=1,
    )

    ecinstruct_rows = [
        json.loads(line)
        for line in (ecinstruct_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    amazon_rows = [
        json.loads(line)
        for line in (amazon_dir / "full.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ecinstruct_manifest = json.loads(ecinstruct_manifest_path.read_text(encoding="utf-8"))
    amazon_manifest = json.loads(amazon_manifest_path.read_text(encoding="utf-8"))

    assert len(ecinstruct_rows) == len(amazon_rows) == 1
    assert ecinstruct_rows[0]["task"] == "Attribute_Value_Extraction"
    assert amazon_rows[0]["parent_asin"] == "asin-1"
    assert ecinstruct_manifest["selection"] == "task == Attribute_Value_Extraction"
    assert amazon_manifest["license"] == "Not specified by the dataset card"
    assert calls == [
        (download.ECINSTRUCT_ID, None, True),
        (download.AMAZON_ID, "raw_meta_All_Beauty", True),
    ]
    for manifest, directory in (
        (ecinstruct_manifest, ecinstruct_dir),
        (amazon_manifest, amazon_dir),
    ):
        for record in manifest["files"]:
            file_bytes = (directory / record["path"]).read_bytes()
            assert hashlib.sha256(file_bytes).hexdigest() == record["sha256"]
            assert record["rows"] == 1


def test_download_esci_rejects_non_positive_sample_size(tmp_path):
    """Reject invalid smoke sample sizes instead of silently downloading all data.

    Args:
        tmp_path: pytest temporary directory that should remain unused.

    Returns:
        None.

    Raises:
        AssertionError: If a zero-size sample is accepted.

    Example:
        See test implementation.
    """
    with pytest.raises(ValueError, match="sample_size must be positive"):
        download.download_esci(tmp_path, sample_size=0)

    assert list(tmp_path.iterdir()) == []

"""Tests for the ESCI raw-data downloader.

Inputs:
    Mocked streaming records and temporary output directories.

Outputs:
    Assertions verifying sampling, provenance checksums, and Hydra sample sizes.
"""

import hashlib
import json

import pandas as pd
import pytest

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

    def __init__(self, rows: list[dict[str, int | str]]) -> None:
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

    def take(self, count: int) -> list[dict[str, int | str]]:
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

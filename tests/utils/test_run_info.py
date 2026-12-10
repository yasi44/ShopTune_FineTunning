"""Tests for experiment environment metadata collection.

Inputs:
    A temporary directory and package-name inputs.

Outputs:
    Assertions confirming the run-info dictionary shape and values.
"""

from datetime import datetime
from unittest.mock import patch

from shoptune.utils.run_info import collect_run_info, get_git_commit


def test_get_git_commit_returns_unknown_without_repository(tmp_path):
    """Verify missing Git metadata has a stable fallback.

    Args:
        tmp_path: pytest temporary directory used as the repository root.

    Returns:
        None.

    Raises:
        AssertionError: If the fallback is not ``"unknown"``.

    Example:
        See test implementation.
    """
    with patch(
        "shoptune.utils.run_info.subprocess.run",
        side_effect=FileNotFoundError,
    ):
        assert get_git_commit(tmp_path) == "unknown"


def test_collect_run_info_has_expected_metadata():
    """Verify package versions and timestamps are collected for an experiment.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If required metadata fields or values are missing.

    Example:
        See test implementation.
    """
    with (
        patch("shoptune.utils.run_info.get_git_commit", return_value="abc123"),
        patch(
            "shoptune.utils.run_info.importlib.metadata.version",
            return_value="1.2.3",
        ),
    ):
        info = collect_run_info(["demo-package"])

    assert info["git_commit"] == "abc123"
    assert info["packages"] == {"demo-package": "1.2.3"}
    assert isinstance(info["python_version"], str)
    datetime.fromisoformat(info["timestamp"])


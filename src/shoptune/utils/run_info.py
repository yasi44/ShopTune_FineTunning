"""Collect environment metadata for reproducible ShopTune experiment runs.

This module gathers source-control, interpreter, dependency, and timestamp
details. The resulting dictionary can later be attached to MLflow runs.

Inputs:
    Optional package names whose installed versions should be recorded.

Outputs:
    A dictionary containing git, Python, package, and timestamp metadata.
"""

import importlib.metadata
import platform
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_PACKAGES: tuple[str, ...] = (
    "hydra-core",
    "omegaconf",
    "structlog",
    "typer",
    "pydantic",
)


def get_git_commit(repository_root: Path | None = None) -> str:
    """Return the current Git commit hash or a safe fallback.

    Args:
        repository_root: Repository directory to inspect. Defaults to the current directory.

    Returns:
        A full commit hash, or ``"unknown"`` if Git or the repository is unavailable.

    Raises:
        None.

    Example:
        >>> isinstance(get_git_commit(), str)
        True
    """
    root = repository_root or Path.cwd()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or "unknown"
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def collect_run_info(package_names: Sequence[str] | None = None) -> dict[str, Any]:
    """Collect source-control and runtime metadata for an ML experiment.

    Args:
        package_names: Package distribution names whose versions should be included.
            Defaults to ShopTune's core dependencies.

    Returns:
        A dictionary with ``git_commit``, ``python_version``, ``packages``, and
        ``timestamp`` fields.

    Raises:
        None.

    Example:
        >>> info = collect_run_info(["pydantic"])
        >>> sorted(info)
        ['git_commit', 'packages', 'python_version', 'timestamp']
    """
    names = tuple(package_names or DEFAULT_PACKAGES)
    package_versions: dict[str, str] = {}
    for name in names:
        try:
            package_versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            package_versions[name] = "not-installed"

    return {
        "git_commit": get_git_commit(),
        "python_version": platform.python_version(),
        "packages": package_versions,
        "timestamp": datetime.now(UTC).isoformat(),
    }

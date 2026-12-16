"""Tests for weighted, reproducible multi-task dataset mixing."""

from collections import Counter
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import write_jsonl
from shoptune.data.schemas import Example, Task
from shoptune.train.mixing import build_training_dataset


def _write_training_rows(path: Path, tasks: tuple[Task, ...], rows_per_task: int) -> None:
    """Write a small valid processed training dataset for a mixing test.

    Args:
        path: Destination JSONL file.
        tasks: Tasks represented in the fixture dataset.
        rows_per_task: Number of unique rows to write for each task.

    Returns:
        None.

    Raises:
        OSError: If the test fixture cannot be written.

    Example:
        >>> _write_training_rows(path, ("search_relevance",), 5)
    """
    examples = [
        Example(
            id=f"{task}-{index}",
            task=task,
            system="Follow the task.",
            input=f"Input {index}",
            output=f"Output {index}",
            source="test",
            split="train",
            meta={},
        )
        for task in tasks
        for index in range(rows_per_task)
    ]
    write_jsonl(path, examples)


def _config(
    processed_dir: Path,
    weights: dict[str, float],
    seed: int = 42,
) -> DictConfig:
    """Create the minimal Hydra config needed by the dataset mixer.

    Args:
        processed_dir: Directory containing the test train JSONL file.
        weights: Per-task sampling weights.
        seed: Seed used for deterministic sampling.

    Returns:
        A Hydra config suitable for ``build_training_dataset``.

    Raises:
        None.

    Example:
        >>> cfg = _config(Path("data/processed"), {"grounded_qa": 1.0})
    """
    return OmegaConf.create(
        {
            "data": {"processed_dir": str(processed_dir)},
            "train": {"seed": seed, "task_mix_weights": weights},
        }
    )


def test_task_weights_determine_final_task_proportions(tmp_path: Path) -> None:
    """The output uses the configured proportions while preserving dataset size.

    Args:
        tmp_path: Temporary directory used for the test dataset.

    Returns:
        None.

    Raises:
        AssertionError: If output task counts differ from configured proportions.

    Example:
        See test implementation.
    """
    train_path = tmp_path / "train.jsonl"
    tasks: tuple[Task, ...] = ("attribute_extraction", "search_relevance", "grounded_qa")
    _write_training_rows(train_path, tasks, rows_per_task=30)
    config = _config(
        tmp_path,
        {
            "attribute_extraction": 0.6,
            "search_relevance": 0.3,
            "grounded_qa": 0.1,
        },
    )

    mixed = build_training_dataset(config)
    counts = Counter(example.task for example in mixed)
    assert len(mixed) == 90
    assert counts == {
        "attribute_extraction": 54,
        "search_relevance": 27,
        "grounded_qa": 9,
    }


def test_same_seed_produces_the_same_example_order(tmp_path: Path) -> None:
    """Repeated runs with one seed return the same shuffled row sequence.

    Args:
        tmp_path: Temporary directory used for the test dataset.

    Returns:
        None.

    Raises:
        AssertionError: If the two seeded output sequences differ.

    Example:
        See test implementation.
    """
    train_path = tmp_path / "train.jsonl"
    tasks: tuple[Task, ...] = ("attribute_extraction", "search_relevance", "grounded_qa")
    _write_training_rows(train_path, tasks, rows_per_task=20)
    config = _config(
        tmp_path,
        {
            "attribute_extraction": 0.5,
            "search_relevance": 0.3,
            "grounded_qa": 0.2,
        },
        seed=17,
    )

    first = build_training_dataset(config, train_path)
    second = build_training_dataset(config, train_path)
    assert [example.id for example in first] == [example.id for example in second]


def test_missing_task_is_skipped_and_remaining_weights_renormalize(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An empty Task C pool is logged and its weight is shared by available tasks.

    Args:
        tmp_path: Temporary directory used for the test dataset.
        caplog: Pytest fixture that captures structured log output.

    Returns:
        None.

    Raises:
        AssertionError: If the absent task is included or not logged.

    Example:
        See test implementation.
    """
    train_path = tmp_path / "train.jsonl"
    tasks: tuple[Task, ...] = ("attribute_extraction", "search_relevance")
    _write_training_rows(train_path, tasks, rows_per_task=10)
    config = _config(
        tmp_path,
        {
            "attribute_extraction": 0.2,
            "search_relevance": 0.3,
            "grounded_qa": 0.5,
        },
    )

    mixed = build_training_dataset(config, train_path)
    counts = Counter(example.task for example in mixed)
    assert len(mixed) == 20
    assert counts == {"attribute_extraction": 8, "search_relevance": 12}
    assert "task_mix_task_skipped" in caplog.text
    assert "task_mix_counts" in caplog.text
    assert "grounded_qa" in caplog.text

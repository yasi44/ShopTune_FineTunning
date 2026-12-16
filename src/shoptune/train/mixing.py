"""Build a reproducible weighted mixture of validated task training examples.

The training dataset is read from the processed train JSONL file, resampled to
the configured per-task proportions, and shuffled with a configured seed.
Tasks without rows are omitted and the remaining task weights are normalized.

Inputs:
    A resolved Hydra configuration and optionally an alternate training JSONL path.

Outputs:
    A shuffled list of validated Example records with the same total length as
    the available input rows.
"""

import math
import random
from collections.abc import Mapping
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example, Task
from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)
TASKS: tuple[Task, ...] = ("attribute_extraction", "search_relevance", "grounded_qa")


def _read_task_weights(cfg: DictConfig) -> dict[Task, float]:
    """Validate and return one non-negative sampling weight for each supported task.

    Args:
        cfg: Resolved Hydra configuration with ``train.task_mix_weights``.

    Returns:
        Sampling weights indexed by task name.

    Raises:
        ValueError: If weights are missing, malformed, non-finite, or negative.

    Example:
        >>> _read_task_weights(cfg)
        {'attribute_extraction': 1.0, 'search_relevance': 1.0, 'grounded_qa': 1.0}
    """
    configured_weights = OmegaConf.select(cfg, "train.task_mix_weights")
    if OmegaConf.is_config(configured_weights):
        configured_weights = OmegaConf.to_container(configured_weights, resolve=True)
    if not isinstance(configured_weights, Mapping):
        raise ValueError("train.task_mix_weights must be a mapping")

    unknown_tasks = set(configured_weights) - set(TASKS)
    if unknown_tasks:
        raise ValueError(f"Unknown tasks in train.task_mix_weights: {sorted(unknown_tasks)}")

    weights: dict[Task, float] = {}
    for task in TASKS:
        if task not in configured_weights:
            raise ValueError(f"train.task_mix_weights must define {task}")
        weight = configured_weights[task]
        if (
            isinstance(weight, bool)
            or not isinstance(weight, int | float)
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(f"Sampling weight for {task} must be a finite non-negative number")
        weights[task] = float(weight)
    return weights


def _allocate_task_counts(
    total_examples: int,
    normalized_weights: Mapping[Task, float],
) -> dict[Task, int]:
    """Allocate the dataset size to tasks using the largest-remainder method.

    Args:
        total_examples: Number of output examples to allocate.
        normalized_weights: Positive task proportions summing to one.

    Returns:
        Integer per-task target counts summing to ``total_examples``.

    Raises:
        ValueError: If weights cannot cover the output dataset.

    Example:
        >>> _allocate_task_counts(10, {"a": 0.6, "b": 0.4})
        {'a': 6, 'b': 4}
    """
    if total_examples < 0 or not normalized_weights:
        raise ValueError("A non-negative dataset size and at least one task are required")

    quotas = {task: total_examples * weight for task, weight in normalized_weights.items()}
    counts = {task: math.floor(quota) for task, quota in quotas.items()}
    remaining = total_examples - sum(counts.values())
    task_order = {task: index for index, task in enumerate(normalized_weights)}
    remainder_order = sorted(
        normalized_weights,
        key=lambda task: (-(quotas[task] - counts[task]), task_order[task]),
    )
    for task in remainder_order[:remaining]:
        counts[task] += 1
    return counts


def build_training_dataset(
    cfg: DictConfig,
    train_path: str | Path | None = None,
) -> list[Example]:
    """Read, weighted-resample, and seeded-shuffle the processed training examples.

    Resampling with replacement preserves the input dataset's total size while
    allowing configured task weights to control the final task proportions.

    Args:
        cfg: Resolved Hydra config with data path, seed, and task weights.
        train_path: Optional JSONL override, primarily useful for focused tests.

    Returns:
        Shuffled validated examples sampled according to the active task weights.

    Raises:
        OSError: If the training JSONL file cannot be read.
        ValueError: If the config, JSONL rows, or task weights are invalid.

    Example:
        >>> mixed = build_training_dataset(cfg)
    """
    configured_seed = OmegaConf.select(cfg, "train.seed")
    if isinstance(configured_seed, bool) or not isinstance(configured_seed, int):
        raise ValueError("train.seed must be an integer")

    if train_path is None:
        processed_dir = OmegaConf.select(cfg, "data.processed_dir")
        if not isinstance(processed_dir, str) or not processed_dir:
            raise ValueError("data.processed_dir must be a non-empty path")
        train_path = Path(processed_dir) / "train.jsonl"

    examples = read_jsonl(train_path)
    task_rows: dict[str, list[Example]] = {task: [] for task in TASKS}
    for example in examples:
        task_rows[example.task].append(example)

    configured_weights = _read_task_weights(cfg)
    for task in TASKS:
        if not task_rows[task]:
            LOGGER.warning(
                "task_mix_task_skipped",
                task=task,
                reason="no_training_rows",
                configured_weight=configured_weights[task],
            )

    active_weights = {
        task: configured_weights[task]
        for task in TASKS
        if task_rows[task] and configured_weights[task] > 0
    }
    if not examples:
        LOGGER.info("task_mix_counts", counts={task: 0 for task in TASKS}, seed=configured_seed)
        return []
    if not active_weights:
        raise ValueError(
            "At least one task with training rows must have a positive sampling weight"
        )

    weight_total = sum(active_weights.values())
    normalized_weights = {task: weight / weight_total for task, weight in active_weights.items()}
    counts = _allocate_task_counts(len(examples), normalized_weights)

    rng = random.Random(configured_seed)
    mixed_examples: list[Example] = []
    for task, count in counts.items():
        mixed_examples.extend(rng.choices(task_rows[task], k=count))
    rng.shuffle(mixed_examples)

    final_counts = {task: sum(example.task == task for example in mixed_examples) for task in TASKS}
    LOGGER.info(
        "task_mix_weights_normalized",
        active_weights=normalized_weights,
        skipped_tasks=[task for task in TASKS if not task_rows[task]],
    )
    LOGGER.info(
        "task_mix_counts",
        counts=final_counts,
        input_count=len(examples),
        output_count=len(mixed_examples),
        seed=configured_seed,
    )
    return mixed_examples

"""Split deduplicated examples into reproducible, product-disjoint datasets.

Products are assigned as indivisible groups, and a task-stratified greedy
assignment targets the train/validation/test proportions from Hydra config.
The frozen test file is checked against its stored SHA256 before reuse.

Inputs:
    Deduplicated Example JSONL rows and configured sizes, seed, and threshold.

Outputs:
    Train, validation, and test JSONL files plus a frozen test SHA256 digest.
"""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import typer

from shoptune.data.dedup import check_leakage
from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example, Task
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

SplitName = Literal["train", "val", "test"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")
LOGGER = get_logger(__name__)


def _canonical_input(text: str) -> str:
    """Canonicalize JSON or plain input text for missing-ID grouping.

    Args:
        text: Example input string.

    Returns:
        Stable NFKC/whitespace-normalized representation.

    Raises:
        None.

    Example:
        >>> _canonical_input('{"b":" tee ","a":1}')
        '{"a":1,"b":"tee"}'
    """

    def normalize_value(value: Any) -> Any:
        if isinstance(value, str):
            normalized = unicodedata.normalize("NFKC", value)
            return " ".join(normalized.split())
        if isinstance(value, Mapping):
            return {
                str(key): normalize_value(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(value, list):
            return [normalize_value(item) for item in value]
        return value

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        normalized = unicodedata.normalize("NFKC", text)
        return " ".join(normalized.split())
    return json.dumps(
        normalize_value(parsed),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _product_group_key(example: Example) -> str:
    """Return a stable group key, preferring the source product ID.

    When the source does not provide an ID, identical canonical inputs share a
    fallback group so repeated records are still kept in one split.

    Args:
        example: Example whose metadata may contain a product ID.

    Returns:
        Product-ID key or deterministic input-hash fallback.

    Raises:
        None.

    Example:
        >>> _product_group_key(example)
        'product:asin-1'
    """
    product_id = example.meta.get("product_id")
    if product_id is not None and str(product_id).strip():
        return f"product:{str(product_id).strip().casefold()}"
    input_hash = hashlib.sha256(_canonical_input(example.input).encode("utf-8")).hexdigest()
    return f"input:{input_hash}"


def _validate_split_parameters(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> None:
    """Validate configured split sizes and seed.

    Args:
        train_size: Desired training examples per task.
        val_size: Desired validation examples per task.
        test_size: Desired test examples per task.
        seed: Random seed for deterministic tie-breaking.

    Returns:
        None.

    Raises:
        ValueError: If sizes are not positive integers or seed is not an integer.

    Example:
        >>> _validate_split_parameters(500, 100, 100, 42)
    """
    sizes = (train_size, val_size, test_size)
    if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in sizes):
        raise ValueError("train, validation, and test sizes must be positive integers")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("split seed must be an integer")


def _assignment_score(
    split: SplitName,
    group_task_counts: Counter[Task],
    current_counts: Mapping[SplitName, Counter[Task]],
    target_counts: Mapping[SplitName, Mapping[Task, float]],
) -> float:
    """Score placing one product group into a split against task targets.

    Args:
        split: Candidate destination.
        group_task_counts: Number of rows per task in this product group.
        current_counts: Rows already assigned to each split and task.
        target_counts: Proportional target rows per split and task.

    Returns:
        Change in normalized squared error from placing the group.

    Raises:
        None.

    Example:
        >>> _assignment_score("train", group_counts, current, targets)
        0.02
    """
    score = 0.0
    for task, group_count in group_task_counts.items():
        target = target_counts[split][task]
        denominator = max(target, 1.0)
        current_error = (current_counts[split][task] - target) / denominator
        updated_error = (current_counts[split][task] + group_count - target) / denominator
        score += updated_error**2 - current_error**2
    return score


def split_examples(
    examples: Iterable[Example],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> dict[SplitName, list[Example]]:
    """Assign all examples to task-stratified, product-disjoint splits.

    Configured sizes define target proportions. When a task has fewer rows than
    the requested total, all its rows are distributed proportionally; product
    groups remain indivisible, so final row counts may be approximate.

    Args:
        examples: Deduplicated examples to split.
        train_size: Desired training examples per task.
        val_size: Desired validation examples per task.
        test_size: Desired test examples per task.
        seed: Seed used for deterministic assignment tie-breaking.

    Returns:
        Example lists keyed by train, val, and test.

    Raises:
        ValueError: If sizes are invalid, input is empty, or there are too few
            product groups to populate all three splits.

    Example:
        >>> splits = split_examples(rows, 500, 100, 100, seed=42)
    """
    _validate_split_parameters(train_size, val_size, test_size, seed)
    rows = list(examples)
    if not rows:
        raise ValueError("cannot split an empty dataset")

    groups: dict[str, list[Example]] = {}
    task_totals: Counter[Task] = Counter()
    for example in rows:
        group_key = _product_group_key(example)
        groups.setdefault(group_key, []).append(example)
        task_totals[example.task] += 1

    requested_total = train_size + val_size + test_size
    ratios = {
        "train": train_size / requested_total,
        "val": val_size / requested_total,
        "test": test_size / requested_total,
    }
    target_counts: dict[SplitName, dict[Task, float]] = {
        split: {task: task_total * ratios[split] for task, task_total in task_totals.items()}
        for split in SPLIT_NAMES
    }
    assigned_counts: dict[SplitName, Counter[Task]] = {split: Counter() for split in SPLIT_NAMES}

    randomizer = random.Random(seed)
    group_items = list(groups.items())
    randomizer.shuffle(group_items)
    group_items.sort(key=lambda item: -len(item[1]))
    group_assignments: dict[str, SplitName] = {}
    for group_key, group_rows in group_items:
        group_task_counts = Counter(example.task for example in group_rows)
        candidate_splits = list(SPLIT_NAMES)
        randomizer.shuffle(candidate_splits)
        selected_split = min(
            candidate_splits,
            key=lambda split: _assignment_score(
                split,
                group_task_counts,
                assigned_counts,
                target_counts,
            ),
        )
        group_assignments[group_key] = selected_split
        assigned_counts[selected_split].update(group_task_counts)

    split_rows: dict[SplitName, list[Example]] = {split: [] for split in SPLIT_NAMES}
    for example in rows:
        split = group_assignments[_product_group_key(example)]
        split_rows[split].append(example.model_copy(update={"split": split}))

    empty_splits = [split for split, split_examples_ in split_rows.items() if not split_examples_]
    if empty_splits:
        raise ValueError(
            "Not enough distinct product groups to populate all splits: " + ", ".join(empty_splits)
        )
    return split_rows


def _serialize_examples(examples: Iterable[Example]) -> bytes:
    """Serialize Example rows exactly as the JSONL writer does.

    Args:
        examples: Rows to serialize.

    Returns:
        UTF-8 bytes with one newline-terminated JSON object per row.

    Raises:
        None.

    Example:
        >>> _serialize_examples([example]).endswith(b"\\n")
        True
    """
    lines = [
        json.dumps(example.model_dump(mode="json"), ensure_ascii=False) + "\n"
        for example in examples
    ]
    return "".join(lines).encode("utf-8")


def _sha256_file(path: Path) -> str:
    """Calculate a file's SHA256 digest.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA256 digest.

    Raises:
        OSError: If the file cannot be read.

    Example:
        >>> len(_sha256_file(Path("data/processed/test.jsonl")))
        64
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_test(test_path: Path, hash_path: Path) -> str:
    """Fail if the saved test file does not match its frozen SHA256.

    Args:
        test_path: Test JSONL file to verify.
        hash_path: File containing the expected lowercase SHA256 digest.

    Returns:
        Verified digest.

    Raises:
        FileNotFoundError: If either frozen file is missing.
        ValueError: If the digest is malformed or the test file has changed.

    Example:
        >>> verify_frozen_test(Path("test.jsonl"), Path("test.sha256"))
    """
    expected_hash = hash_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError(f"{hash_path} does not contain a valid SHA256 digest")
    actual_hash = _sha256_file(test_path)
    if actual_hash != expected_hash:
        raise ValueError(f"Frozen test set changed: expected {expected_hash}, found {actual_hash}")
    return actual_hash


def split_file(
    input_path: Path,
    output_dir: Path,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    threshold: float,
) -> dict[str, Any]:
    """Split a JSONL file, check leakage, and freeze the test split.

    Args:
        input_path: Deduplicated JSONL input.
        output_dir: Directory receiving the three JSONL splits and test hash.
        train_size: Desired training examples per task.
        val_size: Desired validation examples per task.
        test_size: Desired test examples per task.
        seed: Deterministic split seed.
        threshold: Near-duplicate Jaccard threshold for leakage checking.

    Returns:
        Split row counts, leakage status, and frozen test hash.

    Raises:
        OSError: If input or output files cannot be accessed.
        ValueError: If splitting parameters are invalid, leakage is found, or a
            previously frozen test file would change.

    Example:
        >>> split_file(source, Path("data/processed"), 500, 100, 100, 42, 0.85)
    """
    examples = read_jsonl(input_path)
    splits = split_examples(examples, train_size, val_size, test_size, seed)
    leakage = check_leakage(splits["train"], splits["test"], threshold=threshold)
    if leakage["has_leakage"]:
        LOGGER.error("split_leakage_detected", **leakage)
        raise ValueError(
            "Split leakage detected: "
            f"{len(leakage['overlapping_product_ids'])} product ID overlaps and "
            f"{len(leakage['near_duplicate_pairs'])} near-duplicate pairs"
        )

    test_path = output_dir / "test.jsonl"
    hash_path = output_dir / "test.sha256"
    generated_test_hash = hashlib.sha256(_serialize_examples(splits["test"])).hexdigest()
    if hash_path.exists():
        frozen_hash = verify_frozen_test(test_path, hash_path)
        if generated_test_hash != frozen_hash:
            raise ValueError("New split would change the frozen test set")
    elif test_path.exists():
        raise ValueError(
            f"{test_path} exists without {hash_path}; refusing to replace an unverified test set"
        )
    else:
        frozen_hash = generated_test_hash

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", splits["train"])
    write_jsonl(output_dir / "val.jsonl", splits["val"])
    if not hash_path.exists():
        write_jsonl(test_path, splits["test"])
        hash_path.write_text(_sha256_file(test_path) + "\n", encoding="utf-8")
        frozen_hash = verify_frozen_test(test_path, hash_path)

    row_counts = {split: len(split_rows) for split, split_rows in splits.items()}
    report: dict[str, Any] = {
        "row_counts": row_counts,
        "seed": seed,
        "near_duplicate_threshold": threshold,
        "has_leakage": False,
        "test_sha256": frozen_hash,
    }
    LOGGER.info("split_complete", **report)
    return report


app = typer.Typer(no_args_is_help=True)


@app.command()
def split() -> None:
    """Split the configured deduplicated JSONL file into frozen datasets.

    Args:
        None.

    Returns:
        None.

    Raises:
        OSError: If input or output files cannot be accessed.
        ValueError: If the configured split fails validation or has leakage.

    Example:
        ``python -m shoptune.data.split``
    """
    config = load_config()
    split_file(
        input_path=Path(config.data.interim_dir) / "deduped_with_qa.jsonl",
        output_dir=Path(config.data.processed_dir),
        train_size=config.data.train_examples_per_task,
        val_size=config.data.val_examples_per_task,
        test_size=config.data.test_examples_per_task,
        seed=config.train.seed,
        threshold=float(config.data.near_duplicate_threshold),
    )


if __name__ == "__main__":
    app()

"""Remove duplicate examples and detect train/test leakage.

Exact duplicates are identified by a SHA256 hash over canonicalized input and
output text. Near-duplicates use MinHash LSH to find similar token sets, with
exact Jaccard verification for each candidate pair.

Inputs:
    Example JSONL records and, for leakage checks, separate train/test records.

Outputs:
    Deduplicated JSONL records and duplicate/leakage reports.
"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any

import typer
from datasketch import MinHash, MinHashLSH

from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

MINHASH_PERMUTATIONS = 128
LOGGER = get_logger(__name__)


def _normalize_plain_text(text: str) -> str:
    """Apply unicode and whitespace normalization to plain text.

    Args:
        text: Text to normalize.

    Returns:
        NFKC-normalized text with runs of whitespace collapsed.

    Raises:
        None.

    Example:
        >>> _normalize_plain_text(" Ｂlue   tee ")
        'Blue tee'
    """
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split())


def _normalize_json_value(value: Any) -> Any:
    """Canonicalize text recursively inside a JSON-compatible value.

    Args:
        value: Parsed JSON scalar, mapping, or list.

    Returns:
        Value with normalized strings and deterministically ordered object keys.

    Raises:
        None.

    Example:
        >>> _normalize_json_value({"title": " Ｔee "})
        {'title': 'Tee'}
    """
    if isinstance(value, str):
        return _normalize_plain_text(value)
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    return value


def _canonical_text(text: str) -> str:
    """Return canonical JSON text when possible, otherwise normalized plain text.

    Args:
        text: Serialized JSON or plain text field.

    Returns:
        A canonical, whitespace-normalized string.

    Raises:
        None.

    Example:
        >>> _canonical_text('{"b":" tee ","a":1}')
        '{"a":1,"b":"tee"}'
    """
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _normalize_plain_text(text)
    return json.dumps(
        _normalize_json_value(parsed),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _exact_hash(example: Example) -> str:
    """Hash canonicalized input and output fields for exact deduplication.

    Args:
        example: Example to hash.

    Returns:
        Lowercase SHA256 digest.

    Raises:
        None.

    Example:
        >>> len(_exact_hash(example))
        64
    """
    canonical_pair = f"{_canonical_text(example.input)}\0{_canonical_text(example.output)}"
    return hashlib.sha256(canonical_pair.encode("utf-8")).hexdigest()


def exact_dedup(examples: Iterable[Example]) -> tuple[list[Example], int]:
    """Keep the first row for each normalized input/output pair.

    Args:
        examples: Examples in deterministic source order.

    Returns:
        Kept rows and the number of exact duplicates removed.

    Raises:
        None.

    Example:
        >>> kept, removed = exact_dedup([example, duplicate])
    """
    kept: list[Example] = []
    seen_hashes: set[str] = set()
    duplicates_removed = 0
    for example in examples:
        digest = _exact_hash(example)
        if digest in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(digest)
        kept.append(example)
    return kept, duplicates_removed


def _text_tokens(example: Example) -> set[str]:
    """Create unique normalized word tokens from an Example's input and output.

    Args:
        example: Example whose text is compared.

    Returns:
        Case-folded token set used for Jaccard similarity.

    Raises:
        None.

    Example:
        >>> _text_tokens(example)
        {'blue', 'tee', 'exact'}
    """
    text = f"{example.input} {example.output}"
    normalized = _normalize_plain_text(text).casefold()
    return set(re.findall(r"\w+", normalized, flags=re.UNICODE))


def _make_minhash(tokens: set[str]) -> MinHash:
    """Build a MinHash signature from unique word tokens.

    Args:
        tokens: Normalized token set.

    Returns:
        MinHash signature with the project's fixed permutation count.

    Raises:
        None.

    Example:
        >>> signature = _make_minhash({"blue", "tee"})
    """
    signature = MinHash(num_perm=MINHASH_PERMUTATIONS)
    for token in sorted(tokens):
        signature.update(token.encode("utf-8"))
    return signature


def _validate_threshold(threshold: float) -> None:
    """Ensure a Jaccard similarity threshold is supported by MinHash LSH.

    Args:
        threshold: Configured similarity threshold.

    Returns:
        None.

    Raises:
        ValueError: If threshold is not strictly between zero and one.

    Example:
        >>> _validate_threshold(0.85)
    """
    if isinstance(threshold, bool) or not 0.0 < threshold < 1.0:
        raise ValueError("near-duplicate threshold must be greater than 0 and less than 1")


def _jaccard_similarity(first: set[str], second: set[str]) -> float:
    """Calculate exact Jaccard similarity for two token sets.

    Args:
        first: Tokens from the first text.
        second: Tokens from the second text.

    Returns:
        Intersection size divided by union size, or zero for an empty union.

    Raises:
        None.

    Example:
        >>> _jaccard_similarity({"blue", "tee"}, {"blue", "shirt"})
        0.3333333333333333
    """
    union = first | second
    if not union:
        return 0.0
    return len(first & second) / len(union)


def near_dedup(
    examples: Iterable[Example],
    threshold: float,
) -> tuple[list[Example], int]:
    """Remove near-duplicate rows using MinHash LSH candidate search.

    MinHash LSH cheaply narrows comparisons to likely matches. Exact Jaccard
    similarity then verifies each candidate against the configured threshold.

    Args:
        examples: Examples in deterministic source order.
        threshold: Minimum token Jaccard similarity for duplicate removal.

    Returns:
        Kept rows and the number of near-duplicates removed.

    Raises:
        ValueError: If the threshold is not strictly between zero and one.

    Example:
        >>> kept, removed = near_dedup(examples, threshold=0.85)
    """
    _validate_threshold(threshold)
    lsh = MinHashLSH(threshold=threshold, num_perm=MINHASH_PERMUTATIONS)
    kept: list[Example] = []
    kept_tokens: dict[str, set[str]] = {}
    duplicates_removed = 0

    for example in examples:
        tokens = _text_tokens(example)
        duplicate_found = False
        if tokens:
            signature = _make_minhash(tokens)
            for candidate_key in sorted(lsh.query(signature)):
                if _jaccard_similarity(tokens, kept_tokens[candidate_key]) >= threshold:
                    duplicate_found = True
                    break
            if not duplicate_found:
                key = str(len(kept))
                lsh.insert(key, signature)
                kept_tokens[key] = tokens

        if duplicate_found:
            duplicates_removed += 1
        else:
            kept.append(example)

    return kept, duplicates_removed


def _product_id(example: Example) -> str | None:
    """Return a normalized product ID from an Example's metadata.

    Args:
        example: Example whose metadata may contain a product ID.

    Returns:
        A trimmed case-folded product ID, or None when absent.

    Raises:
        None.

    Example:
        >>> _product_id(example)
        'asin-1'
    """
    value = example.meta.get("product_id")
    if value is None:
        return None
    normalized = str(value).strip().casefold()
    return normalized or None


def _get_threshold(threshold: float | None) -> float:
    """Resolve and validate an explicit or configured similarity threshold.

    Args:
        threshold: Optional caller-provided Jaccard threshold.

    Returns:
        Valid threshold from the caller or Hydra config.

    Raises:
        ValueError: If the resolved threshold is outside the allowed range.

    Example:
        >>> _get_threshold(0.85)
        0.85
    """
    if threshold is None:
        threshold = float(load_config().data.near_duplicate_threshold)
    _validate_threshold(threshold)
    return threshold


def check_leakage(
    train: Iterable[Example],
    test: Iterable[Example],
    threshold: float | None = None,
) -> dict[str, Any]:
    """Report overlapping product IDs and near-duplicate text across splits.

    Args:
        train: Training examples.
        test: Test examples.
        threshold: Minimum token Jaccard similarity; defaults to Hydra config.

    Returns:
        Leakage report with overlapping IDs and matching train/test example pairs.

    Raises:
        ValueError: If the resolved similarity threshold is invalid.

    Example:
        >>> check_leakage(train_examples, test_examples)
    """
    similarity_threshold = _get_threshold(threshold)
    train_examples = list(train)
    test_examples = list(test)

    train_products = {
        product_id for example in train_examples if (product_id := _product_id(example)) is not None
    }
    test_products = {
        product_id for example in test_examples if (product_id := _product_id(example)) is not None
    }
    overlapping_product_ids = sorted(train_products & test_products)

    lsh = MinHashLSH(
        threshold=similarity_threshold,
        num_perm=MINHASH_PERMUTATIONS,
    )
    train_tokens: dict[str, set[str]] = {}
    train_examples_by_key: dict[str, Example] = {}
    for index, example in enumerate(train_examples):
        tokens = _text_tokens(example)
        if not tokens:
            continue
        key = str(index)
        lsh.insert(key, _make_minhash(tokens))
        train_tokens[key] = tokens
        train_examples_by_key[key] = example

    near_duplicate_pairs: list[dict[str, str | float]] = []
    for test_example in test_examples:
        tokens = _text_tokens(test_example)
        if not tokens:
            continue
        for train_key in sorted(lsh.query(_make_minhash(tokens))):
            similarity = _jaccard_similarity(tokens, train_tokens[train_key])
            if similarity >= similarity_threshold:
                near_duplicate_pairs.append(
                    {
                        "train_id": train_examples_by_key[train_key].id,
                        "test_id": test_example.id,
                        "jaccard_similarity": round(similarity, 6),
                    }
                )

    return {
        "has_leakage": bool(overlapping_product_ids or near_duplicate_pairs),
        "overlapping_product_ids": overlapping_product_ids,
        "near_duplicate_pairs": near_duplicate_pairs,
    }


def deduplicate_file(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    threshold: float,
) -> dict[str, int | float]:
    """Run exact and near deduplication and write rows plus a removal report.

    Args:
        input_path: Cleaned Example JSONL file.
        output_path: Destination deduplicated JSONL file.
        report_path: Destination JSON report.
        threshold: Minimum token Jaccard similarity for near-duplicate removal.

    Returns:
        Counts for input, output, exact duplicates, and near duplicates.

    Raises:
        OSError: If an input or output path cannot be accessed.
        ValueError: If the input JSONL or similarity threshold is invalid.

    Example:
        >>> deduplicate_file(source, destination, report, threshold=0.85)
    """
    examples = read_jsonl(input_path)
    unique_examples, exact_removed = exact_dedup(examples)
    deduped_examples, near_removed = near_dedup(unique_examples, threshold)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, deduped_examples)
    report: dict[str, int | float] = {
        "input_rows": len(examples),
        "output_rows": len(deduped_examples),
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "total_duplicates_removed": exact_removed + near_removed,
        "near_duplicate_threshold": threshold,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("dedup_complete", **report)
    return report


app = typer.Typer(no_args_is_help=True)


@app.command()
def deduplicate(
    input_path: Annotated[
        Path | None,
        typer.Option(help="Override the configured cleaned input JSONL file."),
    ] = None,
) -> None:
    """Deduplicate the configured or overridden Example JSONL file.

    Args:
        input_path: Optional input override, used by the DVC pipeline after PII scrubbing.

    Returns:
        None.

    Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If the input JSONL or configured threshold is invalid.

    Example:
        ``python -m shoptune.data.dedup --input-path data/interim/pii_scrubbed.jsonl``
    """
    config = load_config()
    interim_dir = Path(config.data.interim_dir)
    deduplicate_file(
        input_path=input_path or interim_dir / "cleaned.jsonl",
        output_path=interim_dir / "deduped.jsonl",
        report_path=Path(config.data.reports_dir) / "dedup_report.json",
        threshold=float(config.data.near_duplicate_threshold),
    )


if __name__ == "__main__":
    app()

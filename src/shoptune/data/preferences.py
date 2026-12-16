"""Build train-only preference pairs from grounded QA examples.

Each pair keeps the original prompt and grounded gold answer, then creates a
deliberately faulty rejected answer using one seeded perturbation.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example
from shoptune.eval.metrics_qa import REFUSAL_TEXT

PERTURBATION_TYPES = (
    "swap_fact_value",
    "unsupported_claim",
    "answer_unanswerable",
    "refuse_answerable",
)
COLOR_ALTERNATIVES: dict[str, str] = {
    "beige": "blue",
    "black": "white",
    "blue": "red",
    "brown": "black",
    "gray": "navy",
    "grey": "navy",
    "green": "purple",
    "navy": "red",
    "orange": "blue",
    "pink": "green",
    "purple": "yellow",
    "red": "green",
    "white": "black",
    "yellow": "blue",
}
SIZE_ALTERNATIVES: dict[str, str] = {
    "xxs": "xl",
    "xs": "large",
    "s": "xl",
    "small": "large",
    "m": "xxl",
    "medium": "small",
    "l": "xs",
    "large": "small",
    "xl": "small",
    "xxl": "medium",
    "xxxl": "small",
}
UNSUPPORTED_CLAIMS = (
    "It also includes a one-year warranty.",
    "It is compatible with all major accessories.",
    "It is made from premium, sustainably sourced materials.",
)
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
COLOR_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(COLOR_ALTERNATIVES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
SIZE_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(SIZE_ALTERNATIVES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _swap_fact_value(answer: str, rng: random.Random) -> str | None:
    """Change one number, color, or size appearing in the gold answer."""
    matches: list[tuple[re.Match[str], str]] = []
    for pattern, alternatives in (
        (NUMBER_PATTERN, None),
        (COLOR_PATTERN, COLOR_ALTERNATIVES),
        (SIZE_PATTERN, SIZE_ALTERNATIVES),
    ):
        for match in pattern.finditer(answer):
            replacement = (
                str(Decimal(match.group()) + 1)
                if alternatives is None
                else alternatives[match.group().lower()]
            )
            matches.append((match, replacement))
    if not matches:
        return None

    match, replacement = rng.choice(matches)
    if match.group().isupper():
        replacement = replacement.upper()
    elif match.group()[0].isupper():
        replacement = replacement.capitalize()
    corrupted = answer[: match.start()] + replacement + answer[match.end() :]
    return corrupted if corrupted != answer else None


def _corrupt_answer(
    answer: str,
    perturbation_type: str,
    rng: random.Random,
) -> str:
    """Return an answer corrupted by the requested perturbation."""
    is_unanswerable = answer == REFUSAL_TEXT
    if perturbation_type == "swap_fact_value":
        corrupted = _swap_fact_value(answer, rng)
        if corrupted is None:
            raise ValueError("swap_fact_value requires a number, color, or size in the answer")
        return corrupted
    if perturbation_type == "unsupported_claim":
        available_claims = [
            claim for claim in UNSUPPORTED_CLAIMS if claim.casefold() not in answer.casefold()
        ]
        if available_claims:
            claim = rng.choice(available_claims)
        else:
            code = rng.randint(100, 999)
            claim = f"It also includes an accessory with model code X{code}."
            while claim.casefold() in answer.casefold():
                code += 1
                claim = f"It also includes an accessory with model code X{code}."
        return f"{answer.rstrip()} {claim}"
    if perturbation_type == "answer_unanswerable":
        if not is_unanswerable:
            raise ValueError("answer_unanswerable requires a gold refusal")
        return "It is available in blue."
    if perturbation_type == "refuse_answerable":
        if is_unanswerable:
            raise ValueError("refuse_answerable requires an answerable gold answer")
        return REFUSAL_TEXT
    raise ValueError(f"Unsupported perturbation type: {perturbation_type!r}")


def _available_perturbations(answer: str) -> list[str]:
    perturbations = ["unsupported_claim"]
    if _swap_fact_value(answer, random.Random(0)) is not None:
        perturbations.append("swap_fact_value")
    if answer == REFUSAL_TEXT:
        perturbations.append("answer_unanswerable")
    else:
        perturbations.append("refuse_answerable")
    return perturbations


def make_preference_pair(
    example: Example,
    rng: random.Random,
    *,
    perturbation_type: str | None = None,
) -> dict[str, Any]:
    """Create one prompt/chosen/rejected pair from a train Task C example."""
    if example.task != "grounded_qa" or example.split != "train":
        raise ValueError("Preference pairs can only be built from train Task C examples")
    available = _available_perturbations(example.output)
    selected = perturbation_type or rng.choice(available)
    if selected not in available:
        raise ValueError(f"Perturbation {selected!r} is not applicable to example {example.id!r}")
    rejected = _corrupt_answer(example.output, selected, rng)
    if rejected == example.output:
        raise ValueError(f"Perturbation did not change answer for example {example.id!r}")

    return {
        "prompt": f"{example.system}\n\n{example.input}",
        "chosen": example.output,
        "rejected": rejected,
        "meta": {
            **example.meta,
            "source_example_id": example.id,
            "perturbation_type": selected,
        },
    }


def generate_preference_pairs(
    examples: Sequence[Example],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate seeded pairs from train Task C rows only.

    Validation/test rows and non-QA tasks are ignored even when passed in the
    same sequence, so they can never leak into the preference dataset.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    return [
        make_preference_pair(example, rng)
        for example in examples
        if example.task == "grounded_qa" and example.split == "train"
    ]


def write_preference_pairs(
    pairs: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write preference pairs as newline-delimited JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def build_preference_pairs(
    train_path: str | Path = "data/processed/train.jsonl",
    output_path: str | Path = "data/interim/preferences_train.jsonl",
    *,
    seed: int = 42,
) -> Path:
    """Read the unified train split and save its grounded-QA preference pairs."""
    examples = read_jsonl(train_path)
    pairs = generate_preference_pairs(examples, seed=seed)
    return write_preference_pairs(pairs, output_path)


def main(argv: Sequence[str] | None = None) -> None:
    """Generate train-only preference pairs from the configured file paths."""
    parser = argparse.ArgumentParser(description="Build grounded-QA preference pairs.")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--output-path", default="data/interim/preferences_train.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    path = build_preference_pairs(args.train_path, args.output_path, seed=args.seed)
    print(f"Wrote train-only preference pairs: {path}")


if __name__ == "__main__":
    main()

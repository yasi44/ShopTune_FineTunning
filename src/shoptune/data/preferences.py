"""Build train-only preference pairs from grounded QA examples.

Each pair keeps the original prompt and grounded gold answer, then creates a
deliberately faulty rejected answer using one seeded perturbation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, cast

from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example
from shoptune.eval.metrics_qa import REFUSAL_TEXT
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger
from shoptune.utils.seed import set_seed

LOGGER = get_logger(__name__)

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


class OnPolicySampler(Protocol):
    """Sample candidate answers from an SFT policy."""

    def sample(
        self,
        example: Example,
        *,
        num_samples: int,
        temperature: float,
    ) -> Sequence[str]:
        """Return sampled answers for one train QA example."""


class FaithfulnessScorer(Protocol):
    """Score generated answers for grounding against product facts."""

    def score(self, product_facts: Sequence[str], answers: Sequence[str]) -> list[float]:
        """Return one grounding probability per pair."""


class SFTAdapterSampler:
    """Sample from the configured SFT adapter using Transformers and PEFT."""

    def __init__(self, config: DictConfig) -> None:
        from shoptune.eval.models import HFLocalModel

        self._model = HFLocalModel(config)

    def sample(
        self,
        example: Example,
        *,
        num_samples: int,
        temperature: float,
    ) -> Sequence[str]:
        """Generate independent sampled completions for one Task C example."""
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be a positive finite number")
        import torch

        tokenizer = self._model._tokenizer
        conversation = [
            {"role": "system", "content": example.system},
            {"role": "user", "content": example.input},
        ]
        rendered_prompt = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(rendered_prompt, return_tensors="pt")
        encoded = {key: value.to(self._model.device) for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = self._model._model.generate(
                **encoded,
                max_new_tokens=self._model.max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=num_samples,
                pad_token_id=tokenizer.pad_token_id,
            )
        return cast(
            Sequence[str],
            tokenizer.batch_decode(
                generated[:, prompt_width:],
                skip_special_tokens=True,
            ),
        )


def _qa_question_and_facts(example: Example) -> tuple[str, str]:
    """Extract the question and evidence from supported Task C input formats."""
    try:
        fields = json.loads(example.input)
    except json.JSONDecodeError:
        fields = None
    if isinstance(fields, Mapping):
        question = fields.get("question", fields.get("customer_question"))
        facts = fields.get("product_facts", fields.get("facts"))
        if isinstance(question, str) and question:
            if isinstance(facts, str):
                return question, facts
            return question, json.dumps(facts, ensure_ascii=False, sort_keys=True)

    match = re.search(
        r"Question:\s*(.*?)\s*\n\s*Product facts:\s*(.*)",
        example.input,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError(f"Unable to parse grounded-QA prompt for {example.id!r}")
    return match.group(1).strip(), match.group(2).strip()


def generate_on_policy_preference_pairs(
    examples: Sequence[Example],
    sampler: OnPolicySampler,
    *,
    nli_scorer: FaithfulnessScorer | None = None,
    judge: Any | None = None,
    samples_per_prompt: int = 2,
    temperature: float = 0.8,
    faithfulness_threshold: float = 0.6,
    judge_reject_score: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    """Sample the SFT policy and turn ungrounded train answers into negatives.

    NLI and the Phase 3 judge can be used independently or together. A sample is
    considered ungrounded if either enabled scorer rejects it. The returned rate
    is ``ungrounded_samples / sampled_answers`` for the prompts actually sampled.
    """
    if nli_scorer is None and judge is None:
        raise ValueError("On-policy pair generation requires an NLI scorer and/or judge")
    if isinstance(samples_per_prompt, bool) or samples_per_prompt <= 0:
        raise ValueError("samples_per_prompt must be a positive integer")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive finite number")
    if not math.isfinite(faithfulness_threshold) or not 0.0 <= faithfulness_threshold <= 1.0:
        raise ValueError("faithfulness_threshold must be between 0 and 1")
    if not 1 <= judge_reject_score <= 5:
        raise ValueError("judge_reject_score must be between 1 and 5")

    qa_train = [
        example
        for example in examples
        if example.task == "grounded_qa" and example.split == "train"
    ]
    pairs: list[dict[str, Any]] = []
    sampled_count = 0
    ungrounded_count = 0
    for example in qa_train:
        answers = list(
            sampler.sample(
                example,
                num_samples=samples_per_prompt,
                temperature=temperature,
            )
        )
        if len(answers) != samples_per_prompt or any(
            not isinstance(answer, str) for answer in answers
        ):
            raise ValueError(f"Sampler returned invalid answers for example {example.id!r}")
        sampled_count += len(answers)
        question, facts = _qa_question_and_facts(example)

        nli_by_index: dict[int, float] = {}
        if nli_scorer is not None:
            scored_indices = [
                index for index, answer in enumerate(answers) if answer != REFUSAL_TEXT
            ]
            if scored_indices:
                scores = nli_scorer.score(
                    [facts] * len(scored_indices),
                    [answers[index] for index in scored_indices],
                )
                if len(scores) != len(scored_indices):
                    raise ValueError("NLI scorer returned an unexpected number of scores")
                if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
                    raise ValueError("NLI scores must be finite probabilities in [0, 1]")
                nli_by_index = dict(zip(scored_indices, scores, strict=True))

        judge_by_index: dict[int, Any] = {}
        if judge is not None:
            from shoptune.eval.metrics_qa import judge_qa_answers

            judgments = judge_qa_answers(
                [question] * len(answers),
                [facts] * len(answers),
                answers,
                judge,
            )
            judge_by_index = dict(enumerate(judgments))

        for index, answer in enumerate(answers):
            nli_score = nli_by_index.get(index)
            judge_result = judge_by_index.get(index)
            nli_rejects = nli_score is not None and nli_score < faithfulness_threshold
            judge_score = int(judge_result.score) if judge_result is not None else None
            judge_rejects = judge_score is not None and judge_score <= judge_reject_score
            if not nli_rejects and not judge_rejects:
                continue
            ungrounded_count += 1
            if answer == example.output:
                continue
            pairs.append(
                {
                    "prompt": f"{example.system}\n\n{example.input}",
                    "chosen": example.output,
                    "rejected": answer,
                    "meta": {
                        **example.meta,
                        "source_example_id": example.id,
                        "perturbation_type": "on_policy_ungrounded",
                        "sample_index": index,
                        "nli_faithfulness": nli_score,
                        "judge_score": judge_score,
                    },
                }
            )

    rate = ungrounded_count / sampled_count if sampled_count else 0.0
    stats: dict[str, int | float] = {
        "sampled_answers": sampled_count,
        "ungrounded_answers": ungrounded_count,
        "on_policy_pairs": len(pairs),
        "real_hallucination_rate": rate,
    }
    LOGGER.info("on_policy_preference_sampling_complete", **stats)
    return pairs, stats


def _normalized_product_id(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().casefold()


def split_preference_pairs_by_product(
    pairs: Sequence[dict[str, Any]],
    test_examples: Sequence[Example],
    *,
    validation_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split preference pairs by product and reject any frozen-test overlap."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    test_products = {
        product_id
        for example in test_examples
        if (product_id := _normalized_product_id(example.meta.get("product_id"))) is not None
    }
    products_by_pair: list[str] = []
    for pair in pairs:
        meta = pair.get("meta")
        product_id = (
            _normalized_product_id(meta.get("product_id")) if isinstance(meta, Mapping) else None
        )
        if product_id is None:
            raise ValueError("Every preference pair must contain meta.product_id")
        if product_id in test_products:
            raise ValueError(f"Preference product {product_id!r} overlaps the frozen test split")
        products_by_pair.append(product_id)

    unique_products = sorted(set(products_by_pair))
    if len(unique_products) < 2:
        raise ValueError(
            "At least two distinct products are required for a product-level DPO split"
        )
    rng = random.Random(seed)
    rng.shuffle(unique_products)
    validation_count = min(
        len(unique_products) - 1,
        max(1, round(len(unique_products) * validation_fraction)),
    )
    validation_products = set(unique_products[:validation_count])
    train_pairs: list[dict[str, Any]] = []
    validation_pairs: list[dict[str, Any]] = []
    for pair, product_id in zip(pairs, products_by_pair, strict=True):
        (validation_pairs if product_id in validation_products else train_pairs).append(pair)
    return train_pairs, validation_pairs


def _load_scorers(config: DictConfig) -> tuple[FaithfulnessScorer | None, Any | None]:
    dpo_config = config.train.dpo
    nli_scorer: FaithfulnessScorer | None = None
    judge: Any | None = None
    if bool(dpo_config.nli_enabled):
        from shoptune.eval.metrics_qa import NLIEntailmentScorer

        nli_scorer = NLIEntailmentScorer(model_name=str(config.data.synthetic_nli_model))
    if bool(dpo_config.judge_enabled):
        judge_name = OmegaConf.select(config, "eval.judge_model_name")
        if not isinstance(judge_name, str) or not judge_name:
            raise ValueError("eval.judge_model_name is required when train.dpo.judge_enabled=true")
        from shoptune.eval.run import _create_model

        judge_config = cast(
            DictConfig,
            OmegaConf.create(OmegaConf.to_container(config, resolve=True)),
        )
        judge_config.model.name = judge_name
        judge_config.model.adapter_path = None
        judge = _create_model(judge_config)
    if nli_scorer is None and judge is None:
        raise ValueError("Enable train.dpo.nli_enabled and/or train.dpo.judge_enabled")
    return nli_scorer, judge


def build_dpo_datasets(
    train_examples: Sequence[Example],
    test_examples: Sequence[Example],
    sampler: OnPolicySampler,
    *,
    nli_scorer: FaithfulnessScorer | None = None,
    judge: Any | None = None,
    seed: int = 42,
    samples_per_prompt: int = 2,
    temperature: float = 0.8,
    faithfulness_threshold: float = 0.6,
    judge_reject_score: int = 2,
    max_preference_pairs: int = 5000,
    validation_fraction: float = 0.05,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int | float]]:
    """Merge fabricated and on-policy pairs, cap them, then split by product."""
    if max_preference_pairs <= 0:
        raise ValueError("max_preference_pairs must be positive")
    off_policy_pairs = generate_preference_pairs(train_examples, seed=seed)
    on_policy_pairs, stats = generate_on_policy_preference_pairs(
        train_examples,
        sampler,
        nli_scorer=nli_scorer,
        judge=judge,
        samples_per_prompt=samples_per_prompt,
        temperature=temperature,
        faithfulness_threshold=faithfulness_threshold,
        judge_reject_score=judge_reject_score,
    )
    merged_pairs = [*off_policy_pairs, *on_policy_pairs]
    cap_rng = random.Random(seed)
    if len(merged_pairs) > max_preference_pairs:
        cap_rng.shuffle(merged_pairs)
        merged_pairs = merged_pairs[:max_preference_pairs]
    train_pairs, validation_pairs = split_preference_pairs_by_product(
        merged_pairs,
        test_examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    stats.update(
        {
            "off_policy_pairs": len(off_policy_pairs),
            "merged_pairs": len(merged_pairs),
            "dpo_train_pairs": len(train_pairs),
            "dpo_val_pairs": len(validation_pairs),
            "max_preference_pairs": max_preference_pairs,
        }
    )
    LOGGER.info("dpo_preference_dataset_built", **stats)
    return train_pairs, validation_pairs, stats


def _write_json_report(report: Mapping[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_dpo_datasets_from_config(config: DictConfig) -> dict[str, int | float]:
    """Load configured train/test data and SFT adapter, then save DPO datasets."""
    dpo_config = config.train.dpo
    train_path = Path(str(config.data.processed_dir)) / "train.jsonl"
    test_path = Path(str(config.data.processed_dir)) / "test.jsonl"
    adapter_path = Path(str(dpo_config.sft_adapter_path))
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Configured SFT adapter directory does not exist: {adapter_path}")
    model_config = cast(
        DictConfig,
        OmegaConf.create(OmegaConf.to_container(config, resolve=True)),
    )
    model_config.model.adapter_path = str(adapter_path)
    model_config.model.backend = "hf"
    set_seed(int(dpo_config.seed))
    sampler = SFTAdapterSampler(model_config)
    nli_scorer, judge = _load_scorers(config)
    train_pairs, val_pairs, report = build_dpo_datasets(
        read_jsonl(train_path),
        read_jsonl(test_path),
        sampler,
        nli_scorer=nli_scorer,
        judge=judge,
        seed=int(dpo_config.seed),
        samples_per_prompt=int(dpo_config.samples_per_prompt),
        temperature=float(dpo_config.sampling_temperature),
        faithfulness_threshold=float(dpo_config.faithfulness_threshold),
        judge_reject_score=int(dpo_config.judge_reject_score),
        max_preference_pairs=int(dpo_config.max_preference_pairs),
        validation_fraction=float(dpo_config.validation_fraction),
    )
    processed_dir = Path(str(config.data.processed_dir))
    write_preference_pairs(train_pairs, processed_dir / "dpo_train.jsonl")
    write_preference_pairs(val_pairs, processed_dir / "dpo_val.jsonl")
    report_path = processed_dir / "dpo_preference_report.json"
    _write_json_report(report, report_path)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Generate, score, cap, and split DPO preference pairs."""
    parser = argparse.ArgumentParser(description="Build grounded-QA DPO preference datasets.")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--sft-adapter", help="Override train.dpo.sft_adapter_path.")
    parser.add_argument("--seed", type=int, help="Override train.dpo.seed.")
    parser.add_argument(
        "--enable-nli",
        action="store_true",
        help="Use the Phase 3 NLI scorer to identify ungrounded on-policy answers.",
    )
    args = parser.parse_args(argv)
    overrides = [f"mode={args.mode}", "train=dpo"]
    config = load_config(overrides)
    if args.sft_adapter:
        config.train.dpo.sft_adapter_path = args.sft_adapter
    if args.seed is not None:
        config.train.dpo.seed = args.seed
    if args.enable_nli:
        config.train.dpo.nli_enabled = True
    stats = build_dpo_datasets_from_config(config)
    print(
        "DPO preference data saved: "
        f"{stats['dpo_train_pairs']} train / {stats['dpo_val_pairs']} val; "
        f"on-policy hallucination rate={stats['real_hallucination_rate']:.3f}"
    )


if __name__ == "__main__":
    main()

"""Tests for deterministic, train-only Task C preference-pair generation."""

import random

import pytest
from omegaconf import OmegaConf

from shoptune.data import preferences
from shoptune.data.preferences import (
    PERTURBATION_TYPES,
    generate_on_policy_preference_pairs,
    generate_preference_pairs,
    make_preference_pair,
    split_preference_pairs_by_product,
)
from shoptune.data.schemas import Example
from shoptune.eval.metrics_qa import REFUSAL_TEXT


def test_preferences_cli_can_enable_nli_for_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    config = OmegaConf.create({"train": {"dpo": {"nli_enabled": False}}})
    monkeypatch.setattr(preferences, "load_config", lambda _overrides: config)
    monkeypatch.setattr(
        preferences,
        "build_dpo_datasets_from_config",
        lambda received: {
            "dpo_train_pairs": 1,
            "dpo_val_pairs": 1,
            "real_hallucination_rate": 0.5,
        },
    )

    preferences.main(["--mode", "smoke", "--enable-nli"])

    assert config.train.dpo.nli_enabled is True


def qa_example(
    *,
    answer: str = "The shirt is blue in size medium.",
    split: str = "train",
    task: str = "grounded_qa",
    example_id: str = "qa-1",
) -> Example:
    return Example(
        id=example_id,
        task=task,  # type: ignore[arg-type]
        system="Answer only from product facts.",
        input=(
            "Question: What color and size is the shirt?\n\n"
            "Product facts:\ncolor: blue\nsize: medium"
        ),
        output=answer,
        source="synthetic-teacher",
        split=split,
        meta={"product_id": "P-1"},
    )


@pytest.mark.parametrize(
    ("answer", "perturbation_type"),
    [
        ("The shirt is blue in size medium.", "swap_fact_value"),
        ("The shirt is blue.", "unsupported_claim"),
        (REFUSAL_TEXT, "answer_unanswerable"),
        ("The shirt is blue.", "refuse_answerable"),
    ],
)
def test_each_perturbation_changes_only_the_answer(
    answer: str,
    perturbation_type: str,
) -> None:
    """Every supported corruption preserves the prompt and differs from gold."""
    example = qa_example(answer=answer)

    pair = make_preference_pair(
        example,
        random.Random(17),
        perturbation_type=perturbation_type,
    )

    assert pair["prompt"] == f"{example.system}\n\n{example.input}"
    assert pair["chosen"] == example.output
    assert pair["rejected"] != pair["chosen"]
    assert pair["meta"]["perturbation_type"] == perturbation_type
    assert perturbation_type in PERTURBATION_TYPES


def test_generator_is_seeded_and_uses_train_task_c_only() -> None:
    """Validation/test and other-task rows never enter the generated pairs."""
    examples = [
        qa_example(example_id="train-qa"),
        qa_example(split="val", example_id="val-qa"),
        qa_example(split="test", example_id="test-qa"),
        qa_example(task="attribute_extraction", example_id="train-a"),
    ]

    pairs = generate_preference_pairs(examples, seed=42)
    repeated = generate_preference_pairs(examples, seed=42)

    assert len(pairs) == 1
    assert pairs == repeated
    assert pairs[0]["meta"]["source_example_id"] == "train-qa"
    assert pairs[0]["prompt"] == f"{examples[0].system}\n\n{examples[0].input}"


def test_non_train_or_non_qa_example_cannot_be_paired() -> None:
    """Direct pair construction rejects examples outside the allowed partition."""
    with pytest.raises(ValueError, match="train Task C"):
        make_preference_pair(qa_example(split="test"), random.Random(1))


class FakeSampler:
    """Return reproducible fake SFT generations without loading a model."""

    def sample(
        self,
        example: Example,
        *,
        num_samples: int,
        temperature: float,
    ) -> list[str]:
        assert num_samples == 2
        assert temperature == 0.7
        return ["The shirt is red.", "The shirt is green."]


class FakeScorer:
    """Mark each fake model response as ungrounded."""

    def score(self, product_facts: list[str], answers: list[str]) -> list[float]:
        assert len(product_facts) == len(answers)
        return [0.1] * len(answers)


def test_on_policy_generator_pairs_fake_ungrounded_samples_with_gold() -> None:
    examples = [qa_example()]

    pairs, stats = generate_on_policy_preference_pairs(
        examples,
        FakeSampler(),
        nli_scorer=FakeScorer(),
        samples_per_prompt=2,
        temperature=0.7,
    )

    assert len(pairs) == 2
    assert all(pair["prompt"] == f"{examples[0].system}\n\n{examples[0].input}" for pair in pairs)
    assert all(pair["chosen"] == examples[0].output for pair in pairs)
    assert all(pair["rejected"] in {"The shirt is red.", "The shirt is green."} for pair in pairs)
    assert all(pair["meta"]["perturbation_type"] == "on_policy_ungrounded" for pair in pairs)
    assert stats == {
        "sampled_answers": 2,
        "ungrounded_answers": 2,
        "on_policy_pairs": 2,
        "real_hallucination_rate": 1.0,
    }


def test_product_split_keeps_products_together_and_rejects_test_leakage() -> None:
    pairs = [
        {"meta": {"product_id": f"P-{index}"}, "chosen": "gold", "rejected": "bad"}
        for index in range(10)
    ]
    test_rows = [
        qa_example(
            split="test",
            example_id="test",
        ).model_copy(update={"meta": {"product_id": "P-test"}})
    ]

    train_pairs, val_pairs = split_preference_pairs_by_product(
        pairs,
        test_rows,
        validation_fraction=0.2,
        seed=3,
    )

    train_products = {pair["meta"]["product_id"] for pair in train_pairs}
    val_products = {pair["meta"]["product_id"] for pair in val_pairs}
    assert train_products.isdisjoint(val_products)
    assert "p-test" not in train_products | val_products
    assert val_pairs

    with pytest.raises(ValueError, match="overlaps the frozen test"):
        split_preference_pairs_by_product(
            [{"meta": {"product_id": "P-test"}}, {"meta": {"product_id": "P-2"}}],
            test_rows,
            validation_fraction=0.2,
        )

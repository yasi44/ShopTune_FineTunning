"""Tests for the rule extractor and Task B classifier adapter without downloads."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

from shoptune.baselines.classical import (
    ClassifierModel,
    build_task_b_training_rows,
    extract_product_attributes,
)
from shoptune.data.schemas import Example


class FakeEntity:
    def __init__(self, text: str, label: str) -> None:
        self.text = text
        self.label_ = label


class FakeNLP:
    def __call__(self, text: str) -> SimpleNamespace:
        assert "red cotton t-shirt" in text.casefold()
        return SimpleNamespace(ents=[FakeEntity("Acme", "ORG")])


class FakeTensor:
    def to(self, device: str) -> FakeTensor:
        return self


class FakeTokenizer:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def __call__(
        self,
        query: str,
        product: str,
        **kwargs: object,
    ) -> dict[str, FakeTensor]:
        self.pairs.append((query, product))
        return {"input_ids": FakeTensor()}


class FakeLogits:
    def __getitem__(self, index: int) -> FakeLogits:
        return self

    def tolist(self) -> list[float]:
        return [0.1, 0.8, 0.05, 0.05]


class FakeClassifier:
    device = "cpu"

    def __call__(self, **inputs: FakeTensor) -> SimpleNamespace:
        return SimpleNamespace(logits=FakeLogits())


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


def _example(
    *,
    example_id: str,
    split: str,
    task: str,
    input_text: str,
    output: str,
) -> Example:
    return Example(
        id=example_id,
        task=task,
        system="Test prompt",
        input=input_text,
        output=output,
        source="test",
        split=split,
        meta={},
    )


def test_rule_extractor_uses_ner_and_regex_for_task_a() -> None:
    input_text = json.dumps(
        {
            "product title": "Red cotton t-shirt, size Medium",
            "product description": "A comfortable everyday top.",
        }
    )

    attributes = extract_product_attributes(input_text, FakeNLP())

    assert attributes.brand == "Acme"
    assert attributes.color == "Red"
    assert attributes.material == "cotton"
    assert attributes.size == "Medium"
    assert attributes.category == "t-shirt"


def test_task_b_rows_use_query_product_pair_and_fixed_label_ids() -> None:
    example = _example(
        example_id="train-1",
        split="train",
        task="search_relevance",
        input_text=json.dumps(
            {
                "query": "red running shoes",
                "product_title": "Blue running shoes",
                "product_bullet_point": "Lightweight mesh upper",
            }
        ),
        output='{"label":"substitute","reason":""}',
    )
    validation_example = example.model_copy(update={"split": "val"})

    rows = build_task_b_training_rows([example, validation_example], limit=1)

    assert len(rows) == 1
    assert rows[0].query == "red running shoes"
    assert rows[0].product == "Blue running shoes Lightweight mesh upper"
    assert rows[0].label_id == 1


def test_classifier_adapter_returns_parseable_relevance_json() -> None:
    tokenizer = FakeTokenizer()
    adapter = ClassifierModel(
        tokenizer,
        FakeClassifier(),
        max_length=128,
        spacy_model_name="unused-in-test",
        torch_module=FakeTorch(),
    )
    example = _example(
        example_id="test-1",
        split="test",
        task="search_relevance",
        input_text=json.dumps({"query": "red shoes", "product_title": "blue shoes"}),
        output='{"label":"substitute","reason":""}',
    )

    response = adapter.generate_for_example(example, "unused prompt")

    assert tokenizer.pairs == [("red shoes", "blue shoes")]
    assert json.loads(response) == {"label": "substitute", "reason": ""}

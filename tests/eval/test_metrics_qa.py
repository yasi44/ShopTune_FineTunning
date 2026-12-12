"""Tests for grounded-QA metrics with mocked NLI and judge implementations."""

import math
import sys
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from shoptune.eval.metrics_qa import (
    REFUSAL_TEXT,
    JudgeResult,
    NLIEntailmentScorer,
    compute_qa_metrics,
    judge_qa_answers,
)
from shoptune.eval.models import TextModel


class MockNliScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[list[str], list[str]]] = []

    def score(self, product_facts: Sequence[str], answers: Sequence[str]) -> list[float]:
        self.calls.append((list(product_facts), list(answers)))
        return self.scores


class MockJudge(TextModel):
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.prompts: list[str] = []

    def generate(self, prompts: list[str]) -> list[str]:
        self.prompts = prompts
        return self.responses


def test_computes_faithfulness_and_refusal_rates_with_mocked_nli() -> None:
    scorer = MockNliScorer([0.8, 0.2])

    metrics = compute_qa_metrics(
        product_facts=["Color: blue.", "Facts omit color.", "Facts are available.", "No facts."],
        answers=["It is blue.", REFUSAL_TEXT, REFUSAL_TEXT, "It is red."],
        answerable=[True, False, True, False],
        nli_scorer=scorer,
    )

    # Non-refusal answers are scored: mean entailment is (0.8 + 0.2) / 2.
    assert metrics.faithfulness == pytest.approx(0.5)
    # One of two unanswerable questions receives the exact refusal.
    assert metrics.correct_refusal_rate == pytest.approx(0.5)
    # One of two answerable questions is incorrectly refused.
    assert metrics.false_refusal_rate == pytest.approx(0.5)
    assert scorer.calls == [
        (
            ["Color: blue.", "No facts."],
            ["It is blue.", "It is red."],
        )
    ]


def test_judges_answers_with_rubric_and_mock_text_model() -> None:
    judge = MockJudge(['{"score":5,"reason":"The answer is supported by the product facts."}'])

    results = judge_qa_answers(
        questions=["What color is it?"],
        product_facts=["The product is blue."],
        answers=["It is blue."],
        judge=judge,
    )

    assert results == [JudgeResult(score=5, reason="The answer is supported by the product facts.")]
    assert "Grounded QA answer relevance rubric" in judge.prompts[0]
    assert '"question": "What color is it?"' in judge.prompts[0]


def test_qa_metrics_leave_unavailable_scores_undefined() -> None:
    metrics = compute_qa_metrics(
        product_facts=["Facts."],
        answers=[REFUSAL_TEXT],
        answerable=[False],
    )

    assert metrics.faithfulness is None
    assert metrics.correct_refusal_rate == 1.0
    assert metrics.false_refusal_rate is None


def test_nli_model_is_loaded_lazily_and_uses_entailment_label(monkeypatch) -> None:
    created_models: list[object] = []

    class MockCrossEncoder:
        def __init__(self, model_name: str, device: str | None) -> None:
            self.model = SimpleNamespace(
                config=SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})
            )
            created_models.append(self)

        def predict(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
            return [[1.0, 2.0, 0.0] for _ in pairs]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=MockCrossEncoder),
    )
    scorer = NLIEntailmentScorer()

    assert created_models == []
    scores = scorer.score(["The product is blue."], ["It is blue."])

    expected = math.exp(2.0) / (math.exp(1.0) + math.exp(2.0) + math.exp(0.0))
    assert scores == pytest.approx([expected])
    assert len(created_models) == 1

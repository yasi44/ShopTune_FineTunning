"""Integration tests for the evaluation runner using a canned TextModel."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from shoptune.data.io import write_jsonl
from shoptune.data.schemas import Example, Task
from shoptune.eval.models import TextModel
from shoptune.eval.run import _parse_cli_arguments, run_evaluation


class CannedTextModel(TextModel):
    """Return predetermined responses and retain prompts for assertions."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.prompts: list[str] = []

    def generate(self, prompts: list[str]) -> list[str]:
        self.prompts.extend(prompts)
        return [next(self.responses) for _ in prompts]


def _example(
    *,
    example_id: str,
    task: Task,
    input_text: str,
    output: str,
    meta: dict[str, object] | None = None,
) -> Example:
    return Example(
        id=example_id,
        task=task,
        system="Test system prompt",
        input=input_text,
        output=output,
        source="test",
        split="test",
        meta=meta or {},
    )


def test_run_evaluation_writes_predictions_metrics_and_skips_unlabelled_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    examples = [
        _example(
            example_id="attribute-1",
            task="attribute_extraction",
            input_text="Acme red cotton shirt",
            output=(
                '{"brand":"Acme","color":"red","material":"cotton",'
                '"size":null,"category":"shirt","extra":{}}'
            ),
        ),
        _example(
            example_id="relevance-1",
            task="search_relevance",
            input_text=json.dumps({"query": "red shirt", "product": "Acme red shirt"}),
            output='{"label":"exact","reason":"Matches the query."}',
            meta={"query_id": "query-1"},
        ),
        _example(
            example_id="relevance-2",
            task="search_relevance",
            input_text=json.dumps({"query": "red shirt", "product": "Cotton red shirt"}),
            output='{"label":"substitute","reason":"Similar product."}',
            meta={"query_id": "query-1"},
        ),
        _example(
            example_id="qa-unlabelled",
            task="grounded_qa",
            input_text='{"question":"What color?","product_facts":{"color":"red"}}',
            output="",
        ),
    ]
    write_jsonl(processed_dir / "test.jsonl", examples)
    config = OmegaConf.create(
        {
            "model": {"name": "fake-model"},
            "data": {"processed_dir": str(processed_dir)},
            "eval": {
                "split": "test",
                "seed": 17,
                "bootstrap_samples": 20,
                "nli_enabled": False,
                "judge_model_name": None,
                "input_price_per_1k_tokens": None,
                "output_price_per_1k_tokens": None,
            },
        }
    )
    model = CannedTextModel(
        [
            (
                '{"brand":"Acme","color":"red","material":"cotton",'
                '"size":null,"category":"shirt","extra":{}}'
            ),
            '{"label":"exact","reason":"Matches the query."}',
            '{"label":"substitute","reason":"Similar product."}',
        ]
    )
    monkeypatch.setattr("shoptune.eval.run.collect_run_info", lambda: {"python": "test"})
    monkeypatch.setattr("shoptune.eval.run.get_git_commit", lambda _root: "abc123")
    monkeypatch.setattr("shoptune.eval.run.set_seed", lambda _seed: None)

    result = run_evaluation(
        config,
        model,
        reports_dir=tmp_path / "reports" / "runs",
    )

    output_dir = tmp_path / "reports" / "runs" / "fake-model"
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    prediction_rows = [
        json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert len(model.prompts) == 3
    assert "Acme red cotton shirt" in model.prompts[0]
    assert "red shirt" in model.prompts[1]
    assert "red shirt" in model.prompts[2]
    assert [row["id"] for row in prediction_rows] == [
        "attribute-1",
        "relevance-1",
        "relevance-2",
    ]
    assert "grounded_qa" not in result["tasks"]
    assert result["example_count"] == 3
    assert result["git_hash"] == "abc123"
    assert result["run_info"] == {"python": "test", "git_commit": "abc123"}
    assert saved_metrics["tasks"]["attribute_extraction"]["exact_match_rate"]["value"] == 1.0
    assert (
        saved_metrics["tasks"]["search_relevance"]["classification_on_valid_predictions"][
            "accuracy"
        ]["value"]
        == 1.0
    )
    assert saved_metrics["predictions_path"] == str(predictions_path)
    assert result["system"]["mean_tokens_per_second"]["value"] is not None


def test_cli_arguments_map_model_and_split_overrides() -> None:
    limit, overrides = _parse_cli_arguments(
        ["--limit", "3", "model=org/model-name", "split=val", "backend=openai_compat"]
    )

    assert limit == 3
    assert overrides == [
        "model.name=org/model-name",
        "eval.split=val",
        "model.backend=openai_compat",
    ]


def test_sft_cli_selects_adapter_backend_and_maps_adapter_path() -> None:
    limit, overrides = _parse_cli_arguments(["model=sft", "adapter=outputs/sft/run-id/adapter"])

    assert limit is None
    assert overrides == [
        "model.backend=sft",
        'model.adapter_path="outputs/sft/run-id/adapter"',
    ]


def test_dpo_cli_selects_dpo_backend_and_maps_adapter_path() -> None:
    limit, overrides = _parse_cli_arguments(["model=dpo", "adapter=outputs/dpo/run-id/adapter"])

    assert limit is None
    assert overrides == [
        "model.backend=dpo",
        'model.adapter_path="outputs/dpo/run-id/adapter"',
    ]

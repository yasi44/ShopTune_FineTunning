"""Tests for registering SFT adapters in a temporary MLflow registry."""

import json
from pathlib import Path

import pytest

from shoptune.train import registry

mlflow = pytest.importorskip("mlflow")


def test_register_adapter_logs_artifacts_eval_metric_tags_and_latest_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = (tmp_path / "registry.db").as_posix()
    tracking_uri = f"sqlite:///{database_path}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)

    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "test/base-model"}),
        encoding="utf-8",
    )
    (adapter_path / "adapter_model.safetensors").write_bytes(b"test-weights")

    eval_metrics = {
        "tasks": {
            "attribute_extraction": {"exact_match_rate": {"value": 0.75, "ci_95": [0.6, 0.9]}}
        },
        "system": {"mean_tokens_per_second": {"value": 12.5, "ci_95": [10.0, 15.0]}},
    }

    registered = registry.register_adapter(adapter_path, eval_metrics)
    newer = registry.register_adapter(adapter_path, eval_metrics)
    latest = registry.get_latest_version()

    client = mlflow.tracking.MlflowClient()
    assert latest is not None
    assert int(newer.version) > int(registered.version)
    assert latest.version == newer.version
    assert latest.name == "shoptune-sft"
    assert latest.tags["eval.tasks.attribute_extraction.exact_match_rate"] == "0.75"
    assert latest.tags["eval.tasks.attribute_extraction.exact_match_rate.ci_95"] == "[0.6,0.9]"
    assert latest.tags["eval.system.mean_tokens_per_second"] == "12.5"
    assert "adapter" in {item.path for item in client.list_artifacts(newer.run_id)}


def test_latest_version_returns_none_when_registry_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)

    assert registry.get_latest_version() is None


def test_register_adapter_supports_separate_dpo_model_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = (tmp_path / "dpo-registry.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database_path}")
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "test/base-model"}),
        encoding="utf-8",
    )
    (adapter_path / "adapter_model.safetensors").write_bytes(b"test-weights")

    registered = registry.register_adapter(
        adapter_path,
        {"tasks": {"grounded_qa": {"faithfulness": {"value": 0.8, "ci_95": [0.7, 0.9]}}}},
        model_name="shoptune-dpo",
    )

    assert registered.name == "shoptune-dpo"
    assert registered.tags["eval.tasks.grounded_qa.faithfulness"] == "0.8"

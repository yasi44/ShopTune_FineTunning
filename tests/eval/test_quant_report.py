from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from shoptune.eval import quant_report
from shoptune.eval.models import TextModel


class FakeModel(TextModel):
    def generate(self, prompts: list[str]) -> list[str]:
        return ["fake response" for _ in prompts]


def _metrics(scale: float = 1.0) -> dict[str, object]:
    return {
        "tasks": {
            "attribute_extraction": {"exact_match_rate": {"value": 0.9 * scale}},
            "search_relevance": {
                "classification_on_valid_predictions": {
                    "accuracy": {"value": 0.8 * scale},
                    "macro_f1": {"value": 0.7 * scale},
                    "ndcg_at_10": {"value": 0.75 * scale},
                }
            },
            "grounded_qa": {
                "faithfulness": {"value": 0.85 * scale},
                "correct_refusal_rate": {"value": 0.8 * scale},
                "false_refusal_rate": {"value": 0.1},
            },
        },
        "system": {
            "mean_tokens_per_second": {"value": 12.0},
            "latency_p95_seconds": {"value": 1.5},
        },
    }


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    merged = tmp_path / "merged"
    awq = tmp_path / "awq"
    gguf = tmp_path / "model-Q4_K_M.gguf"
    merged.mkdir()
    awq.mkdir()
    (merged / "weights.bin").write_bytes(b"bf16")
    (awq / "weights.bin").write_bytes(b"awq")
    gguf.write_bytes(b"gguf-model")
    return merged, awq, gguf


def test_report_runs_each_fake_variant_on_test_and_calculates_quality_loss(tmp_path):
    merged, awq, gguf = _paths(tmp_path)
    config = OmegaConf.create({"eval": {"seed": 11}, "model": {}})
    calls: list[tuple[str, str, int | None]] = []

    def fake_runner(config, model, *, split, limit, reports_dir):
        calls.append((str(config.model.backend), split, limit))
        assert isinstance(model, FakeModel)
        return _metrics(1.0 if config.model.name == str(merged.resolve()) else 0.95)

    report_path = quant_report.evaluate_variants(
        config,
        merged_path=merged,
        awq_path=awq,
        gguf_path=gguf,
        gguf_api_base="http://localhost:8080/v1",
        limit=2,
        reports_dir=tmp_path / "runs",
        report_path=tmp_path / "quantization.md",
        runner=fake_runner,
        model_factory=lambda _config: FakeModel(),
    )

    report = report_path.read_text(encoding="utf-8")
    assert calls == [("hf", "test", 2), ("hf", "test", 2), ("openai_compat", "test", 2)]
    assert "merged-bf16" in report
    assert "gguf-q4_k_m" in report
    assert "5.00" in report
    assert "12.00" in report
    assert "1.50" in report


def test_gguf_variant_uses_openai_compatible_model(tmp_path, monkeypatch):
    merged, awq, gguf = _paths(tmp_path)
    config = OmegaConf.create({"eval": {"seed": 42}, "model": {"api_base": None}})
    constructed: list[tuple[str, str, str]] = []

    class CapturingModel(FakeModel):
        def __init__(self, model_config):
            constructed.append(
                (
                    str(model_config.model.backend),
                    str(model_config.model.api_base),
                    str(model_config.model.name),
                )
            )

    monkeypatch.setattr(quant_report, "HFLocalModel", CapturingModel)
    monkeypatch.setattr(quant_report, "OpenAICompatModel", CapturingModel)

    quant_report.evaluate_variants(
        config,
        merged_path=merged,
        awq_path=awq,
        gguf_path=gguf,
        gguf_api_base="http://127.0.0.1:8080/v1",
        gguf_model_name="test-gguf",
        report_path=tmp_path / "report.md",
        runner=lambda *_args, **_kwargs: _metrics(),
    )

    assert constructed[-1] == ("openai_compat", "http://127.0.0.1:8080/v1", "test-gguf")

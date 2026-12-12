"""Tests for zero-shot model selection and runner delegation."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from shoptune.baselines import zero_shot
from shoptune.eval.models import TextModel


class FakeTextModel(TextModel):
    """Minimal model implementation used to prove inference can be injected."""

    def generate(self, prompts: list[str]) -> list[str]:
        return ["{}" for _ in prompts]


@pytest.mark.parametrize(
    ("mode_name", "expected_model"),
    [
        ("smoke", "Qwen/Qwen2.5-0.5B-Instruct"),
        ("full", "Qwen/Qwen2.5-7B-Instruct"),
    ],
)
def test_select_base_model_uses_configured_mode(
    mode_name: str,
    expected_model: str,
) -> None:
    config = OmegaConf.create(
        {
            "mode": {"name": mode_name},
            "model": {
                "name": "placeholder",
                "zero_shot_base_models": {
                    "smoke": "Qwen/Qwen2.5-0.5B-Instruct",
                    "full": "Qwen/Qwen2.5-7B-Instruct",
                },
            },
        }
    )

    assert zero_shot.select_base_model(config) == expected_model
    assert config.model.name == expected_model


def test_run_zero_shot_delegates_to_shared_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = OmegaConf.create(
        {
            "mode": {"name": "smoke"},
            "model": {
                "name": "placeholder",
                "zero_shot_base_models": {"smoke": "Qwen/Qwen2.5-0.5B-Instruct"},
            },
        }
    )
    fake_model = FakeTextModel()
    captured: dict[str, object] = {}

    def capture_evaluation(
        active_config,
        active_model,
        *,
        limit: int | None,
        reports_dir: str | Path,
    ) -> dict[str, str]:
        captured["model_name"] = active_config.model.name
        captured["model"] = active_model
        captured["limit"] = limit
        captured["reports_dir"] = reports_dir
        return {"status": "evaluated"}

    monkeypatch.setattr(zero_shot, "run_evaluation", capture_evaluation)

    result = zero_shot.run_zero_shot(
        config,
        model=fake_model,
        limit=2,
        reports_dir=tmp_path / "runs",
    )

    assert result == {"status": "evaluated"}
    assert captured == {
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "model": fake_model,
        "limit": 2,
        "reports_dir": tmp_path / "runs",
    }


def test_zero_shot_rejects_unknown_mode() -> None:
    config = OmegaConf.create(
        {
            "mode": {"name": "debug"},
            "model": {"zero_shot_base_models": {"smoke": "model"}},
        }
    )

    with pytest.raises(ValueError, match="mode.name"):
        zero_shot.select_base_model(config)


def test_cli_arguments_keep_hydra_overrides() -> None:
    limit, overrides = zero_shot._parse_cli_arguments(
        ["--limit", "3", "mode=full", "eval.split=test"]
    )

    assert limit == 3
    assert overrides == ["mode=full", "eval.split=test"]

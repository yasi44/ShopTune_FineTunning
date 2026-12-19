"""Task-aware client for the project's OpenAI-compatible inference endpoint."""

from __future__ import annotations

from typing import Literal

from omegaconf import DictConfig

from shoptune.data.schemas import ProductAttributes, RelevanceLabel
from shoptune.eval.models import ChatMessage, OpenAICompatModel

TaskName = Literal["A", "B", "C"]


class ShopTuneClient:
    """Add task schemas and response validation to an OpenAI-compatible model."""

    def __init__(self, config: DictConfig) -> None:
        self.model = OpenAICompatModel(config)

    def generate(self, task: TaskName, prompt: str) -> str | ProductAttributes | RelevanceLabel:
        """Generate a task response; validate JSON outputs for Tasks A and B."""
        conversation: list[list[ChatMessage]] = [[{"role": "user", "content": prompt}]]
        if task == "A":
            response: str = self.model.generate_chat(
                conversation,
                extra_body={"structured_outputs": {"json": ProductAttributes.model_json_schema()}},
            )[0]
            try:
                return ProductAttributes.model_validate_json(response)
            except ValueError as exc:
                raise ValueError("Server returned invalid Task A JSON") from exc
        if task == "B":
            response = self.model.generate_chat(
                conversation,
                extra_body={"structured_outputs": {"json": RelevanceLabel.model_json_schema()}},
            )[0]
            try:
                return RelevanceLabel.model_validate_json(response)
            except ValueError as exc:
                raise ValueError("Server returned invalid Task B JSON") from exc
        if task == "C":
            return self.model.generate_chat(conversation)[0]
        raise ValueError(f"Unsupported task: {task}")

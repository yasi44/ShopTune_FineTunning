"""Timeout, retry, and Phase 3 few-shot fallback for model calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

import structlog

from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel, Task
from shoptune.eval.models import ChatTextModel

logger = structlog.get_logger("shoptune.api.resilience")
_CALL_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="shoptune-model")


class ModelClient(Protocol):
    """Minimal primary inference interface."""

    def generate(self, task: str, prompt: str) -> Any: ...


@dataclass(frozen=True)
class GenerationOutcome:
    """Value returned by inference and whether Phase 3 fallback generated it."""

    value: Any
    fallback_used: bool


def build_phase3_few_shot_fallback() -> Callable[[str, str], Any]:
    """Return a lazy callable backed by the Phase 3 embedding-retrieved baseline."""
    delegate: Callable[[str, str], Any] | None = None
    initialize_lock = Lock()

    def initialize() -> Callable[[str, str], Any]:
        from shoptune.baselines.few_shot import (
            EMBEDDING_MODEL_NAME,
            FewShotTextModel,
            _load_embedding_encoder,
            build_task_embedding_indices,
        )
        from shoptune.baselines.zero_shot import select_base_model
        from shoptune.eval.run import _create_model
        from shoptune.utils.config import load_config

        config = load_config()
        select_base_model(config)
        config.model.backend = "hf"
        config.model.adapter_path = None
        encoder = _load_embedding_encoder(EMBEDDING_MODEL_NAME)
        train_path = Path(str(config.data.processed_dir)) / "train.jsonl"
        indices = build_task_embedding_indices(train_path, encoder)
        chat_model = _create_model(config)
        if not isinstance(chat_model, ChatTextModel):
            raise TypeError("Phase 3 few-shot fallback requires a chat-capable model")
        few_shot = FewShotTextModel(chat_model, indices, encoder)
        task_map: dict[str, Task] = {
            "A": "attribute_extraction",
            "B": "search_relevance",
            "C": "grounded_qa",
        }

        def generate(task_code: str, prompt: str) -> Any:
            task = task_map[task_code]
            example = Example(
                id=f"api-fallback-{task_code}",
                task=task,
                system="Use the task instructions and product data supplied in the input.",
                input=prompt,
                output="",
                source="api-fallback",
                split="test",
                meta={},
            )
            text = few_shot.generate_for_example(example, prompt)
            if task_code == "A":
                return ProductAttributes.model_validate_json(text)
            if task_code == "B":
                return RelevanceLabel.model_validate_json(text)
            return text

        return generate

    def generate(task: str, prompt: str) -> Any:
        nonlocal delegate
        if delegate is None:
            with initialize_lock:
                if delegate is None:
                    delegate = initialize()
        return delegate(task, prompt)

    return generate


class ResilientModelClient:
    """Run primary inference with bounded retries and a configured fallback."""

    def __init__(
        self,
        primary: ModelClient,
        fallback: Callable[[str, str], Any],
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.25,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout_seconds <= 0 or max_retries < 0 or backoff_seconds < 0:
            raise ValueError("timeout must be positive; retries and backoff cannot be negative")
        self.primary = primary
        self.fallback = fallback
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.sleeper = sleeper

    def generate(self, task: str, prompt: str) -> GenerationOutcome:
        """Retry model failures with exponential backoff, then run the few-shot baseline."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            future: Future[Any] = _CALL_POOL.submit(self.primary.generate, task, prompt)
            try:
                return GenerationOutcome(future.result(timeout=self.timeout_seconds), False)
            except Exception as error:
                future.cancel()
                last_error = error
                if attempt < self.max_retries:
                    delay = self.backoff_seconds * (2**attempt)
                    logger.warning(
                        "model_request_retry",
                        task=task,
                        attempt=attempt + 1,
                        retry_delay_seconds=delay,
                        error=str(error),
                    )
                    self.sleeper(delay)

        logger.warning("model_fallback_used", task=task, error=str(last_error))
        return GenerationOutcome(self.fallback(task, prompt), True)

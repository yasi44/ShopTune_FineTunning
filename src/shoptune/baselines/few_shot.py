"""Evaluate with task-specific, embedding-retrieved training demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig

from shoptune.baselines.zero_shot import select_base_model
from shoptune.data.io import read_jsonl
from shoptune.data.prompts import (
    ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    GROUNDED_QA_SYSTEM_PROMPT,
    SEARCH_RELEVANCE_SYSTEM_PROMPT,
)
from shoptune.data.schemas import Example, Task
from shoptune.data.split import _product_group_key
from shoptune.eval.models import ChatMessage, ChatTextModel, TextModel
from shoptune.eval.run import TASK_ORDER, _create_model, run_evaluation
from shoptune.utils.config import load_config

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_K = 5
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "shoptune" / "few-shot"
SYSTEM_PROMPTS: dict[Task, str] = {
    "attribute_extraction": ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    "search_relevance": SEARCH_RELEVANCE_SYSTEM_PROMPT,
    "grounded_qa": GROUNDED_QA_SYSTEM_PROMPT,
}


class EmbeddingEncoder(Protocol):
    """Describe the sentence-embedding API needed by retrieval."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class TaskEmbeddingIndex:
    """Hold normalized embeddings for the training examples of one task."""

    task: Task
    examples: tuple[Example, ...]
    embeddings: NDArray[np.float32]

    def retrieve(
        self,
        query_embedding: NDArray[np.float32],
        *,
        query_product_key: str,
        k: int = DEFAULT_K,
    ) -> list[Example]:
        """Return the k nearest train examples, excluding the query product."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        query_vector = np.asarray(query_embedding, dtype=np.float32)
        if query_vector.ndim != 1 or query_vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimensions do not match the task index")
        query_norm = float(np.linalg.norm(query_vector))
        if not np.isfinite(query_norm) or query_norm == 0:
            raise ValueError("Query embedding must have a finite, non-zero norm")
        query_vector = query_vector / query_norm

        excluded_product_key = query_product_key.casefold()
        scores = self.embeddings @ query_vector
        eligible = [
            (float(scores[index]), example)
            for index, example in enumerate(self.examples)
            if _product_identity(example) != excluded_product_key
        ]
        if len(eligible) < k:
            raise ValueError(
                f"Task {self.task!r} has only {len(eligible)} eligible training examples; "
                f"{k} are required"
            )
        ranked = sorted(eligible, key=lambda item: (-item[0], item[1].id))
        return [example for _, example in ranked[:k]]


def _product_identity(example: Example) -> str:
    """Use the splitter's product ID or canonical-input fallback identity."""
    return _product_group_key(example)


def _normalized_embeddings(
    encoder: EmbeddingEncoder,
    sentences: Sequence[str],
) -> NDArray[np.float32]:
    encoded = encoder.encode(
        list(sentences),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(encoded, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(sentences):
        raise ValueError("Embedding encoder returned an unexpected number of vectors")
    if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
        raise ValueError("Embedding encoder returned empty or non-finite vectors")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms == 0):
        raise ValueError("Embedding encoder returned a zero vector")
    return np.asarray(embeddings / norms[:, None], dtype=np.float32)


def _cache_fingerprint(
    task: Task,
    examples: Sequence[Example],
    model_name: str,
) -> str:
    payload = [
        {
            "id": example.id,
            "input": example.input,
            "product_key": _product_identity(example),
        }
        for example in examples
    ]
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{task}\0{model_name}\0{serialized}".encode()).hexdigest()


def _load_cached_embeddings(
    cache_path: Path,
    task: Task,
    examples: Sequence[Example],
    model_name: str,
    fingerprint: str,
) -> NDArray[np.float32]:
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_task = str(cache["task"].item())
        cache_model = str(cache["model_name"].item())
        cache_fingerprint = str(cache["fingerprint"].item())
        cached_ids = np.asarray(cache["example_ids"], dtype=str).tolist()
        cached_product_keys = np.asarray(cache["product_keys"], dtype=str).tolist()
        embeddings = np.asarray(cache["embeddings"], dtype=np.float32)

    expected_ids = [example.id for example in examples]
    expected_product_keys = [_product_identity(example) for example in examples]
    if (
        cache_task != task
        or cache_model != model_name
        or cache_fingerprint != fingerprint
        or cached_ids != expected_ids
        or cached_product_keys != expected_product_keys
        or embeddings.ndim != 2
        or embeddings.shape[0] != len(examples)
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError(f"Embedding cache metadata does not match {cache_path}")
    return embeddings


def build_task_embedding_indices(
    train_path: str | Path,
    encoder: EmbeddingEncoder,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> dict[Task, TaskEmbeddingIndex]:
    """Build or load per-task embeddings using rows whose split is exactly train."""
    examples = read_jsonl(train_path)
    train_examples = [example for example in examples if example.split == "train"]
    if not train_examples:
        raise ValueError(f"No training examples found in {train_path}")

    cache_directory = Path(cache_dir)
    indices: dict[Task, TaskEmbeddingIndex] = {}
    for task in TASK_ORDER:
        task_examples = tuple(example for example in train_examples if example.task == task)
        if not task_examples:
            continue
        fingerprint = _cache_fingerprint(task, task_examples, embedding_model_name)
        cache_key = hashlib.sha256(f"{task}\0{fingerprint}".encode()).hexdigest()[:20]
        cache_path = cache_directory / f"{task}-{cache_key}.npz"
        if cache_path.exists():
            embeddings = _load_cached_embeddings(
                cache_path,
                task,
                task_examples,
                embedding_model_name,
                fingerprint,
            )
        else:
            embeddings = _normalized_embeddings(
                encoder,
                [example.input for example in task_examples],
            )
            if embeddings.shape[0] != len(task_examples):
                raise ValueError(f"Embedding count does not match {task!r} training examples")
            cache_directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                task=np.asarray(task),
                model_name=np.asarray(embedding_model_name),
                fingerprint=np.asarray(fingerprint),
                example_ids=np.asarray([example.id for example in task_examples], dtype=str),
                product_keys=np.asarray(
                    [_product_identity(example) for example in task_examples],
                    dtype=str,
                ),
                embeddings=embeddings,
            )

        indices[task] = TaskEmbeddingIndex(task, task_examples, embeddings)
    return indices


def retrieve_examples(
    index: TaskEmbeddingIndex,
    query_example: Example,
    encoder: EmbeddingEncoder,
    *,
    k: int = DEFAULT_K,
) -> list[Example]:
    """Embed a test input and retrieve the closest eligible training examples."""
    if query_example.split != "test":
        raise ValueError("Few-shot demonstration retrieval is restricted to test examples")
    if query_example.task != index.task:
        raise ValueError("Query task does not match the task-specific embedding index")
    query_embedding = _normalized_embeddings(encoder, [query_example.input])[0]
    return index.retrieve(
        query_embedding,
        query_product_key=_product_identity(query_example),
        k=k,
    )


def _load_embedding_encoder(model_name: str) -> EmbeddingEncoder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Few-shot retrieval requires sentence-transformers; install shoptune[eval-nli]."
        ) from exc
    encoder: EmbeddingEncoder = SentenceTransformer(model_name)
    return encoder


class FewShotTextModel(TextModel):
    """Add retrieved examples as user/assistant turns for each evaluation input."""

    def __init__(
        self,
        chat_model: ChatTextModel,
        indices: dict[Task, TaskEmbeddingIndex],
        encoder: EmbeddingEncoder,
        *,
        k: int = DEFAULT_K,
    ) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        self._chat_model = chat_model
        self._indices = indices
        self._encoder = encoder
        self._k = k
        self._prepared_messages: dict[str, list[ChatMessage]] = {}

    def generate(self, prompts: list[str]) -> list[str]:
        raise RuntimeError("FewShotTextModel requires Example context from the evaluation runner")

    def input_text_for_example(self, example: Example, prompt: str) -> str:
        messages = self._prepare_messages(example)
        self._prepared_messages[example.id] = messages
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)

    def generate_for_example(self, example: Example, prompt: str) -> str:
        messages = self._prepared_messages.pop(example.id, None)
        if messages is None:
            messages = self._prepare_messages(example)
        responses = self._chat_model.generate_chat([messages])
        if len(responses) != 1:
            raise ValueError(
                "ChatTextModel.generate_chat must return one response per conversation"
            )
        return responses[0]

    def _prepare_messages(self, example: Example) -> list[ChatMessage]:
        try:
            index = self._indices[example.task]
        except KeyError as exc:
            raise ValueError(f"No train embedding index exists for task {example.task!r}") from exc
        demonstrations = retrieve_examples(index, example, self._encoder, k=self._k)
        messages: list[ChatMessage] = [{"role": "system", "content": SYSTEM_PROMPTS[example.task]}]
        for demonstration in demonstrations:
            messages.extend(
                [
                    {"role": "user", "content": demonstration.input},
                    {"role": "assistant", "content": demonstration.output},
                ]
            )
        messages.append({"role": "user", "content": example.input})
        return messages


def run_few_shot(
    config: DictConfig,
    *,
    chat_model: ChatTextModel | None = None,
    embedding_encoder: EmbeddingEncoder | None = None,
    limit: int | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    reports_dir: str | Path = "reports/runs",
) -> dict[str, Any]:
    """Evaluate the selected base model with cached, task-specific demonstrations."""
    select_base_model(config)
    encoder = (
        embedding_encoder
        if embedding_encoder is not None
        else _load_embedding_encoder(EMBEDDING_MODEL_NAME)
    )
    train_path = Path(str(config.data.processed_dir)) / "train.jsonl"
    indices = build_task_embedding_indices(
        train_path,
        encoder,
        cache_dir=cache_dir,
    )
    selected_model = chat_model if chat_model is not None else _create_model(config)
    if not isinstance(selected_model, ChatTextModel):
        raise TypeError("Few-shot evaluation requires a chat-capable model backend")
    few_shot_model = FewShotTextModel(selected_model, indices, encoder)
    return run_evaluation(config, few_shot_model, limit=limit, reports_dir=reports_dir)


def _parse_cli_arguments(
    argv: Sequence[str] | None,
) -> tuple[int | None, list[str]]:
    parser = argparse.ArgumentParser(description="Evaluate with retrieved few-shot examples.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N split examples.")
    arguments, overrides = parser.parse_known_args(argv)
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a positive integer")
    return arguments.limit, overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Load Hydra overrides and launch few-shot evaluation."""
    limit, overrides = _parse_cli_arguments(argv)
    run_few_shot(load_config(overrides), limit=limit)


if __name__ == "__main__":
    main()

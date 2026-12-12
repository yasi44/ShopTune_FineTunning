"""Tests for train-only few-shot retrieval and chat-turn construction."""

from pathlib import Path

import numpy as np

from shoptune.baselines.few_shot import (
    EMBEDDING_MODEL_NAME,
    FewShotTextModel,
    build_task_embedding_indices,
    retrieve_examples,
)
from shoptune.data.io import write_jsonl
from shoptune.data.prompts import ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT
from shoptune.data.schemas import Example
from shoptune.eval.models import ChatMessage, ChatTextModel


class LookupEncoder:
    """Map known texts to deterministic vectors without external model downloads."""

    def __init__(self) -> None:
        self.calls = 0
        self.vectors = {
            "query": [1.0, 0.0],
            "train-0": [1.0, 0.0],
            "train-1": [0.99, 0.1],
            "train-2": [0.8, 0.6],
            "train-3": [0.6, 0.8],
            "train-4": [0.3, 0.95],
            "train-5": [0.0, 1.0],
            "validation": [1.0, 0.0],
            "test-only": [1.0, 0.0],
        }

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        self.calls += 1
        return np.asarray([self.vectors[sentence] for sentence in sentences], dtype=np.float32)


class NeverEncode:
    """Fail if a supposedly cached train index tries to recompute embeddings."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        raise AssertionError("Expected the embedding cache to be used")


class RecordingChatModel(ChatTextModel):
    """Capture real role-tagged turns instead of generating model output."""

    def __init__(self) -> None:
        self.conversations: list[list[ChatMessage]] = []

    def generate(self, prompts: list[str]) -> list[str]:
        raise AssertionError("Few-shot generation should use chat conversations")

    def generate_chat(self, conversations: list[list[ChatMessage]]) -> list[str]:
        self.conversations.extend(conversations)
        return ["canned answer" for _ in conversations]


def _example(
    example_id: str,
    split: str,
    product_id: str | None,
    input_text: str,
) -> Example:
    return Example(
        id=example_id,
        task="attribute_extraction",
        system=ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
        input=input_text,
        output=f'{{"brand":"brand-{example_id}","color":null,"material":null,'
        '"size":null,"category":null,"extra":{}}',
        source="test",
        split=split,
        meta={"product_id": product_id},
    )


def _build_index(
    train_path: Path,
    cache_dir: Path,
    encoder: LookupEncoder,
    *,
    missing_first_product_id: bool = False,
):
    examples = [
        _example(
            f"train-{index}",
            "train",
            None if missing_first_product_id and index == 0 else f"product-{index}",
            f"train-{index}",
        )
        for index in range(6)
    ]
    examples.extend(
        [
            _example("validation-only", "val", "validation-product", "validation"),
            _example("test-only", "test", "test-product", "test-only"),
        ]
    )
    write_jsonl(train_path, examples)
    indices = build_task_embedding_indices(
        train_path,
        encoder,
        cache_dir=cache_dir,
        embedding_model_name=EMBEDDING_MODEL_NAME,
    )
    return indices["attribute_extraction"]


def test_retrieval_returns_five_train_examples_and_excludes_query_product(
    tmp_path: Path,
) -> None:
    encoder = LookupEncoder()
    index = _build_index(tmp_path / "train.jsonl", tmp_path / "cache", encoder)
    query = _example("query-row", "test", "product-0", "query")

    retrieved = retrieve_examples(index, query, encoder, k=5)

    assert len(retrieved) == 5
    assert all(example.split == "train" for example in retrieved)
    assert all(example.meta["product_id"] != "product-0" for example in retrieved)
    assert all(
        example.id != "validation-only" and example.id != "test-only" for example in retrieved
    )
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1


def test_retrieval_excludes_same_input_when_product_id_is_missing(tmp_path: Path) -> None:
    encoder = LookupEncoder()
    index = _build_index(
        tmp_path / "train.jsonl",
        tmp_path / "cache",
        encoder,
        missing_first_product_id=True,
    )
    query = _example("query-row", "test", None, "train-0")

    retrieved = retrieve_examples(index, query, encoder, k=5)

    assert len(retrieved) == 5
    assert all(example.id != "train-0" for example in retrieved)


def test_cached_index_loads_without_reencoding(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    encoder = LookupEncoder()
    index = _build_index(tmp_path / "train.jsonl", cache_dir, encoder)
    assert encoder.calls == 1

    cached_indices = build_task_embedding_indices(
        tmp_path / "train.jsonl",
        NeverEncode(),
        cache_dir=cache_dir,
        embedding_model_name=EMBEDDING_MODEL_NAME,
    )

    assert cached_indices["attribute_extraction"].examples == index.examples


def test_few_shot_model_sends_actual_chat_turns(tmp_path: Path) -> None:
    encoder = LookupEncoder()
    index = _build_index(tmp_path / "train.jsonl", tmp_path / "cache", encoder)
    chat_model = RecordingChatModel()
    few_shot_model = FewShotTextModel(
        chat_model,
        {"attribute_extraction": index},
        encoder,
    )
    query = _example("query-row", "test", "product-0", "query")

    prompt_text = few_shot_model.input_text_for_example(query, "unused runner prompt")
    response = few_shot_model.generate_for_example(query, "unused runner prompt")

    conversation = chat_model.conversations[0]
    assert response == "canned answer"
    assert conversation[0] == {
        "role": "system",
        "content": ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    }
    assert len(conversation) == 12
    assert conversation[-1] == {"role": "user", "content": "query"}
    assert [message["role"] for message in conversation] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert len(prompt_text) > len(query.input)

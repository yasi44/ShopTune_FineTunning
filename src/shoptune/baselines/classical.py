"""Train a DeBERTa relevance classifier and run a rule-based attribute baseline."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel
from shoptune.eval.models import TextModel
from shoptune.eval.run import run_evaluation
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger
from shoptune.utils.seed import set_seed

LOGGER = get_logger(__name__)
TaskBLabel = Literal["exact", "substitute", "complement", "irrelevant"]
TASK_B_LABELS: tuple[TaskBLabel, ...] = ("exact", "substitute", "complement", "irrelevant")
TASK_B_LABEL_TO_ID = {label: index for index, label in enumerate(TASK_B_LABELS)}

COLOR_TERMS = (
    "dark blue",
    "light blue",
    "navy blue",
    "off white",
    "black",
    "blue",
    "brown",
    "clear",
    "gold",
    "gray",
    "green",
    "grey",
    "ivory",
    "orange",
    "pink",
    "purple",
    "red",
    "silver",
    "white",
    "yellow",
)
MATERIAL_TERMS = (
    "stainless steel",
    "polyester",
    "aluminum",
    "ceramic",
    "cotton",
    "denim",
    "leather",
    "linen",
    "nylon",
    "plastic",
    "rubber",
    "silk",
    "steel",
    "wood",
    "wool",
)
CATEGORY_TERMS = (
    "wireless headphones",
    "running shoes",
    "sneakers",
    "headphones",
    "t-shirt",
    "blouse",
    "dress",
    "fan",
    "hoodie",
    "jacket",
    "jeans",
    "pants",
    "shirt",
    "shoes",
    "socks",
    "sweater",
)
SIZE_PATTERN = re.compile(
    r"\b(?:xxxs|xxs|xs|small|medium|large|xxxl|xxl|xl|"
    r"\d+(?:\.\d+)?\s?(?:lb|lbs|oz|kg|g|ml|l|cm|mm|in|inch|inches))\b",
    re.IGNORECASE,
)


class _Entity(Protocol):
    text: str
    label_: str


class _Document(Protocol):
    ents: Sequence[_Entity]


class NERPipeline(Protocol):
    """Describe the small spaCy NER interface used by the rule extractor."""

    def __call__(self, text: str) -> _Document: ...


@dataclass(frozen=True)
class TaskBTrainingRow:
    """Keep a paired query/product input and numeric relevance target together."""

    query: str
    product: str
    label_id: int


def _input_fields(input_text: str) -> dict[str, Any]:
    try:
        fields = json.loads(input_text)
    except json.JSONDecodeError:
        return {}
    return fields if isinstance(fields, dict) else {}


def _flatten_text(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [text for item in value for text in _flatten_text(item)]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _flatten_text(item)]
    return []


def _field_value(fields: Mapping[str, Any], *names: str) -> str | None:
    accepted_names = {name.casefold().replace("_", " ") for name in names}
    for key, value in fields.items():
        if key.casefold().replace("_", " ") in accepted_names and isinstance(value, str):
            candidate = value.strip()
            if candidate:
                return candidate
    return None


def _find_term(terms: Sequence[str], text: str) -> str | None:
    for term in terms:
        match = re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE)
        if match is not None:
            return match.group(0)
    return None


def extract_product_attributes(input_text: str, nlp: NERPipeline) -> ProductAttributes:
    """Extract basic attributes from product facts using regexes and spaCy NER."""
    fields = _input_fields(input_text)
    text = " ".join(_flatten_text(fields)) if fields else input_text
    document = nlp(text)

    brand = _field_value(fields, "brand", "product brand")
    if brand is None:
        organizations = [entity.text.strip() for entity in document.ents if entity.label_ == "ORG"]
        products = [entity.text.strip() for entity in document.ents if entity.label_ == "PRODUCT"]
        brand = next((name for name in organizations + products if name), None)

    category = _field_value(fields, "category", "product category")
    material = _field_value(fields, "material", "product material")
    color = _field_value(fields, "color", "product color")
    size = _field_value(fields, "size", "product size")

    return ProductAttributes(
        brand=brand,
        color=color or _find_term(COLOR_TERMS, text),
        material=material or _find_term(MATERIAL_TERMS, text),
        size=size or (match.group(0) if (match := SIZE_PATTERN.search(text)) else None),
        category=category or _find_term(CATEGORY_TERMS, text),
        extra={},
    )


def _task_b_pair(example: Example) -> tuple[str, str]:
    fields = _input_fields(example.input)
    if not fields:
        raise ValueError(f"Task B example {example.id!r} input must be a JSON object")
    query = _field_value(fields, "query", "search query")
    if query is None:
        raise ValueError(f"Task B example {example.id!r} has no query text")

    product_parts: list[str] = []
    for key in (
        "product_title",
        "product",
        "product_bullet_point",
        "product_description",
        "product_brand",
    ):
        value = _field_value(fields, key)
        if value is not None and value not in product_parts:
            product_parts.append(value)
    if not product_parts:
        raise ValueError(f"Task B example {example.id!r} has no product text")
    return query, " ".join(product_parts)


def build_task_b_training_rows(
    examples: Sequence[Example],
    *,
    limit: int | None = None,
) -> list[TaskBTrainingRow]:
    """Select labeled train examples and encode their four-way relevance targets."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("Task B training limit must be a positive integer or None")

    train_examples = [
        example
        for example in examples
        if example.task == "search_relevance"
        and example.split == "train"
        and example.output.strip()
    ]
    if limit is not None:
        train_examples = train_examples[:limit]
    rows: list[TaskBTrainingRow] = []
    for example in train_examples:
        query, product = _task_b_pair(example)
        try:
            label = RelevanceLabel.model_validate_json(example.output).label
        except ValueError as exc:
            raise ValueError(f"Task B example {example.id!r} has an invalid label") from exc
        rows.append(TaskBTrainingRow(query, product, TASK_B_LABEL_TO_ID[label]))
    if not rows:
        raise ValueError("No labeled Task B training examples were found")
    return rows


def _load_spacy_ner(model_name: str) -> NERPipeline:
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "The Task A classical baseline requires spaCy; install shoptune[eval-classical]."
        ) from exc
    try:
        nlp: NERPipeline = spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model {model_name!r} is missing; install it with "
            f"'python -m spacy download {model_name}'."
        ) from exc
    return nlp


def _config_value(config: DictConfig, path: str) -> Any:
    value = OmegaConf.select(config, path)
    if value is None:
        raise ValueError(f"Hydra config must define {path}")
    return value


def _fine_tune_task_b(
    config: DictConfig,
    rows: Sequence[TaskBTrainingRow],
) -> tuple[Any, Any, Path]:
    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Task B fine-tuning requires the optional dependencies; "
            "install shoptune[eval-classical]."
        ) from exc

    model_name = _config_value(config, "model.classical.task_b_model_name")
    epochs = _config_value(config, "model.classical.epochs")
    batch_size = _config_value(config, "model.classical.per_device_train_batch_size")
    learning_rate = _config_value(config, "model.classical.learning_rate")
    max_length = _config_value(config, "model.classical.max_length")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model.classical.task_b_model_name must be a non-empty string")
    if isinstance(epochs, bool) or not isinstance(epochs, int | float) or epochs <= 0:
        raise ValueError("model.classical.epochs must be positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("model.classical.per_device_train_batch_size must be positive")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, int | float)
        or learning_rate <= 0
    ):
        raise ValueError("model.classical.learning_rate must be positive")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("model.classical.max_length must be positive")

    output_directory = Path(str(config.train.output_dir)) / str(
        _config_value(config, "model.classical.output_subdir")
    )
    seed = int(config.train.seed)
    set_seed(seed)
    LOGGER.info(
        "classical_task_b_training_started",
        model=model_name,
        examples=len(rows),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        output_dir=str(output_directory),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(TASK_B_LABELS),
        id2label=dict(enumerate(TASK_B_LABELS)),
        label2id=TASK_B_LABEL_TO_ID,
    )
    dataset = Dataset.from_dict(
        {
            "query": [row.query for row in rows],
            "product": [row.product for row in rows],
            "labels": [row.label_id for row in rows],
        }
    )

    def tokenize_batch(batch: dict[str, Any]) -> dict[str, Any]:
        encoded_batch: dict[str, Any] = tokenizer(
            batch["query"],
            batch["product"],
            truncation=True,
            max_length=max_length,
        )
        return encoded_batch

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["query", "product"],
    )
    training_arguments = TrainingArguments(
        output_dir=str(output_directory),
        num_train_epochs=float(epochs),
        per_device_train_batch_size=batch_size,
        learning_rate=float(learning_rate),
        seed=seed,
        save_strategy="no",
        logging_strategy="epoch",
        disable_tqdm=True,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()
    output_directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_directory)
    tokenizer.save_pretrained(output_directory)
    LOGGER.info("classical_task_b_training_complete", output_dir=str(output_directory))
    return tokenizer, model, output_directory


class ClassifierModel(TextModel):
    """Adapt Task A rules and a trained Task B classifier to the eval runner."""

    def __init__(
        self,
        tokenizer: Any,
        classifier: Any,
        *,
        max_length: int,
        spacy_model_name: str,
        nlp: NERPipeline | None = None,
        torch_module: Any = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._classifier = classifier
        self._max_length = max_length
        self._spacy_model_name = spacy_model_name
        self._nlp = nlp
        self._torch_module = torch_module

    def generate(self, prompts: list[str]) -> list[str]:
        raise RuntimeError("ClassifierModel requires Example context from the evaluation runner")

    def generate_for_example(self, example: Example, prompt: str) -> str:
        del prompt
        if example.task == "attribute_extraction":
            nlp = self._nlp or _load_spacy_ner(self._spacy_model_name)
            self._nlp = nlp
            return extract_product_attributes(example.input, nlp).model_dump_json()
        if example.task == "search_relevance":
            query, product = _task_b_pair(example)
            return self._predict_relevance(query, product)
        raise ValueError(f"Classical baseline does not support task {example.task!r}")

    def _predict_relevance(self, query: str, product: str) -> str:
        if self._torch_module is None:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "Task B inference requires PyTorch; install shoptune[eval-classical]."
                ) from exc
            self._torch_module = torch

        encoded = self._tokenizer(
            query,
            product,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
        )
        device = getattr(self._classifier, "device", None)
        if device is not None:
            encoded = {key: value.to(device) for key, value in encoded.items()}
        with self._torch_module.inference_mode():
            logits = self._classifier(**encoded).logits
        scores = logits[0].tolist()
        if (
            not isinstance(scores, list)
            or len(scores) != len(TASK_B_LABELS)
            or not all(isinstance(score, int | float) and math.isfinite(score) for score in scores)
        ):
            raise ValueError("DeBERTa classifier returned malformed four-class logits")
        label_id = max(range(len(scores)), key=lambda index: scores[index])
        return RelevanceLabel(label=TASK_B_LABELS[label_id], reason="").model_dump_json()


def run_classical(
    config: DictConfig,
    *,
    limit: int | None = None,
    reports_dir: str | Path = "reports/runs",
) -> dict[str, Any]:
    """Train Task B on the configured train split and evaluate Tasks A and B."""
    train_path = Path(str(config.data.processed_dir)) / "train.jsonl"
    examples = read_jsonl(train_path)
    train_limit = _config_value(config, "model.classical.train_limit")
    if train_limit is not None and (
        isinstance(train_limit, bool) or not isinstance(train_limit, int) or train_limit <= 0
    ):
        raise ValueError("model.classical.train_limit must be a positive integer or null")
    rows = build_task_b_training_rows(examples, limit=train_limit)
    tokenizer, classifier, _ = _fine_tune_task_b(config, rows)

    max_length = int(_config_value(config, "model.classical.max_length"))
    spacy_model_name = str(_config_value(config, "model.classical.spacy_model_name"))
    model = ClassifierModel(
        tokenizer,
        classifier,
        max_length=max_length,
        spacy_model_name=spacy_model_name,
    )
    config.model.name = "classical-deberta-v3-base"
    return run_evaluation(config, model, limit=limit, reports_dir=reports_dir)


def _parse_cli_arguments(
    argv: Sequence[str] | None,
) -> tuple[int | None, list[str]]:
    parser = argparse.ArgumentParser(description="Run the DeBERTa and rule-based baselines.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N split examples.")
    arguments, overrides = parser.parse_known_args(argv)
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a positive integer")
    return arguments.limit, overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Load Hydra overrides and launch the classical baseline."""
    limit, overrides = _parse_cli_arguments(argv)
    run_classical(load_config(overrides), limit=limit)


if __name__ == "__main__":
    main()

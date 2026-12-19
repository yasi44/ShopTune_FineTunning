"""Model adapters used by the evaluation harness.

The adapters share one ``generate`` interface so evaluation can compare local
Transformers models with OpenAI-compatible endpoints.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, TypedDict

from omegaconf import DictConfig, OmegaConf

from shoptune.data.schemas import Example


class ChatMessage(TypedDict):
    """Represent one message in a model chat conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class TextModel(ABC):
    """Define the interface expected by evaluation code."""

    @abstractmethod
    def generate(self, prompts: list[str]) -> list[str]:
        """Generate one response for each prompt, preserving prompt order."""

    def input_text_for_example(self, example: Example, prompt: str) -> str:
        """Return the text used to estimate this request's input length."""
        return prompt

    def generate_for_example(self, example: Example, prompt: str) -> str:
        """Generate one response, allowing contextual models to use example metadata."""
        responses = self.generate([prompt])
        if len(responses) != 1:
            raise ValueError("TextModel.generate must return one response per prompt")
        return responses[0]


class ChatTextModel(TextModel):
    """Extend a text model with true multi-turn chat generation."""

    @abstractmethod
    def generate_chat(self, conversations: list[list[ChatMessage]]) -> list[str]:
        """Generate one response for each sequence of role-tagged chat messages."""


def _required_model_name(config: DictConfig) -> str:
    name = OmegaConf.select(config, "model.name")
    if not isinstance(name, str) or not name:
        raise ValueError("Hydra config must define a non-empty model.name")
    return name


def _positive_int(config: DictConfig, path: str, default: int) -> int:
    value = OmegaConf.select(config, path, default=default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Hydra config value {path} must be a positive integer")
    return value


def _read_adapter_config(adapter_path_value: Any) -> tuple[Path, str]:
    if not isinstance(adapter_path_value, str | Path) or not str(adapter_path_value).strip():
        raise ValueError("model.adapter_path must be a non-empty path")

    adapter_path = Path(adapter_path_value).expanduser()
    if not adapter_path.is_dir():
        raise ValueError(f"Adapter path must be an existing directory: {adapter_path}")

    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(f"Adapter directory is missing adapter_config.json: {adapter_path}")
    try:
        adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read adapter config: {config_path}") from exc

    if not isinstance(adapter_config, dict):
        raise ValueError(f"Adapter config must contain a JSON object: {config_path}")
    base_model_name = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model_name, str) or not base_model_name.strip():
        raise ValueError(f"Adapter config must define base_model_name_or_path: {config_path}")
    return adapter_path.resolve(), base_model_name


class HFLocalModel(ChatTextModel):
    """Run batched local generation with a base model and optional LoRA adapter."""

    def __init__(self, config: DictConfig) -> None:
        model_config = OmegaConf.select(config, "model")
        if not isinstance(model_config, DictConfig):
            raise ValueError("Hydra config must define the model group")

        adapter_path_value = OmegaConf.select(config, "model.adapter_path", default=None)
        adapter_details = (
            _read_adapter_config(adapter_path_value) if adapter_path_value is not None else None
        )
        self.adapter_path = adapter_details[0] if adapter_details is not None else None
        self.model_name = (
            adapter_details[1] if adapter_details is not None else _required_model_name(config)
        )

        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HFLocalModel requires the optional dependencies; install shoptune[eval-hf]."
            ) from exc

        peft_model_class: Any | None = None
        if self.adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "LoRA adapter evaluation requires PEFT; install shoptune[eval-hf]."
                ) from exc
            peft_model_class = PeftModel

        self.max_new_tokens = _positive_int(config, "model.generation.max_new_tokens", 128)
        self.batch_size = _positive_int(config, "eval.batch_size", 8)

        configured_device = OmegaConf.select(config, "model.device", default="auto")
        if not isinstance(configured_device, str) or not configured_device:
            raise ValueError("Hydra config value model.device must be a non-empty string")
        if configured_device == "auto":
            configured_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = configured_device

        revision = OmegaConf.select(config, "model.revision")
        trust_remote_code = bool(OmegaConf.select(config, "model.trust_remote_code", default=False))
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if self._tokenizer.pad_token is None:
            if self._tokenizer.eos_token is None:
                raise ValueError("Tokenizer must define a pad token or an EOS token")
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

        self._model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if self.adapter_path is not None:
            if peft_model_class is None:
                raise RuntimeError("PEFT adapter loader was not initialized")
            self._model = peft_model_class.from_pretrained(
                self._model,
                str(self.adapter_path),
                is_trainable=False,
            )
        self._model.to(self.device)
        self._model.eval()

    def generate(self, prompts: list[str]) -> list[str]:
        """Generate greedy responses in configured batches."""
        return self.generate_chat([[{"role": "user", "content": prompt}] for prompt in prompts])

    def generate_chat(self, conversations: list[list[ChatMessage]]) -> list[str]:
        """Generate greedy responses from role-tagged conversation turns."""
        import torch

        responses: list[str] = []
        for start in range(0, len(conversations), self.batch_size):
            conversation_batch = conversations[start : start + self.batch_size]
            templated_prompts = [
                self._tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for conversation in conversation_batch
            ]
            encoded = self._tokenizer(
                templated_prompts,
                return_tensors="pt",
                padding=True,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            prompt_width = encoded["input_ids"].shape[1]

            with torch.inference_mode():
                generated = self._model.generate(
                    **encoded,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self._tokenizer.pad_token_id,
                )

            responses.extend(
                self._tokenizer.batch_decode(
                    generated[:, prompt_width:],
                    skip_special_tokens=True,
                )
            )
        return responses


class OpenAICompatModel(ChatTextModel):
    """Generate responses through an OpenAI-compatible chat-completions API."""

    def __init__(self, config: DictConfig) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAICompatModel requires the optional dependency; install shoptune[eval-api]."
            ) from exc

        self.model_name = _required_model_name(config)
        self.max_new_tokens = _positive_int(config, "model.generation.max_new_tokens", 128)
        temperature = OmegaConf.select(config, "model.generation.temperature", default=0.0)
        if isinstance(temperature, bool) or not isinstance(temperature, int | float):
            raise ValueError("Hydra config value model.generation.temperature must be numeric")
        if temperature < 0:
            raise ValueError("Hydra config value model.generation.temperature cannot be negative")

        api_base = OmegaConf.select(config, "model.api_base")
        if api_base is not None and not isinstance(api_base, str):
            raise ValueError("Hydra config value model.api_base must be a string or null")
        api_key_env = OmegaConf.select(config, "model.api_key_env", default="OPENAI_API_KEY")
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ValueError("Hydra config value model.api_key_env must be a non-empty string")
        api_key = os.getenv(api_key_env)
        if not api_key and not api_base:
            raise ValueError(
                f"Set {api_key_env} or configure model.api_base for an OpenAI-compatible endpoint"
            )

        request_timeout = OmegaConf.select(config, "model.request_timeout_seconds", default=30.0)
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, int | float)
            or request_timeout <= 0
        ):
            raise ValueError("Hydra config value model.request_timeout_seconds must be positive")
        self._client: Any = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=api_base,
            timeout=float(request_timeout),
        )
        self.temperature = float(temperature)

    def generate(self, prompts: list[str]) -> list[str]:
        """Generate one response per prompt using chat completions."""
        return self.generate_chat([[{"role": "user", "content": prompt}] for prompt in prompts])

    def generate_chat(
        self,
        conversations: list[list[ChatMessage]],
        *,
        extra_body: dict[str, Any] | None = None,
    ) -> list[str]:
        """Generate one response per role-tagged conversation."""
        responses: list[str] = []
        for conversation in conversations:
            completion = self._client.chat.completions.create(
                model=self.model_name,
                messages=conversation,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                **({"extra_body": extra_body} if extra_body is not None else {}),
            )
            content = completion.choices[0].message.content
            if not isinstance(content, str):
                raise ValueError("OpenAI-compatible endpoint returned an empty response")
            responses.append(content)
        return responses

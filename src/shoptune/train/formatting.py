"""Prepare ShopTune chat examples for supervised fine-tuning.

This module converts unified data-schema records into chat messages, renders
them with a tokenizer chat template, and masks prompt/system tokens in labels.

Inputs:
    An Example record and a Hugging Face tokenizer with an apply_chat_template method.

Outputs:
    A rendered chat string, token IDs, and completion-only labels for use by
    supervised fine-tuning code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

from shoptune.data.schemas import Example


class ChatMessage(TypedDict):
    """Represent one role-tagged message in a chat conversation.

    Args:
        role: One of system, user, or assistant.
        content: Text contained in the message.
    """

    role: Literal["system", "user", "assistant"]
    content: str


class ChatTokenizer(Protocol):
    """Describe the tokenizer operations needed to format a training example.

    This Protocol lets the formatter work with Hugging Face-compatible
    tokenizers without importing Transformers at module load time.
    """

    def apply_chat_template(
        self,
        messages: Sequence[ChatMessage],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: object,
    ) -> str | list[int]:
        """Render and optionally tokenize chat messages.

        Args:
            messages: Role-tagged chat messages.
            tokenize: Whether to return token IDs instead of rendered text.
            add_generation_prompt: Whether to append the assistant turn prefix.
            **kwargs: Tokenizer-specific arguments.

        Returns:
            Rendered chat text or a list of token IDs.

        Raises:
            TypeError: If the tokenizer receives incompatible arguments.
        """

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs into text.

        Args:
            token_ids: Token IDs to decode.
            skip_special_tokens: Whether special tokens should be omitted.

        Returns:
            Decoded text.

        Raises:
            TypeError: If token_ids has an unsupported type.
        """


@dataclass(frozen=True)
class FormattedExample:
    """Store one tokenized chat example and completion-only labels.

    Args:
        text: Chat text rendered with the tokenizer template.
        messages: The system, user, and assistant messages sent to the tokenizer.
        input_ids: Token IDs for the complete rendered chat example.
        labels: Label for every input token; prompt and system tokens use -100.

    Returns:
        A tokenized training example.
    """

    text: str
    messages: tuple[ChatMessage, ...]
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


def example_to_messages(example: Example) -> tuple[ChatMessage, ...]:
    """Convert a unified Example into system, user, and assistant messages.

    Args:
        example: Validated record from the unified JSONL schema.

    Returns:
        A tuple containing the system, user, and assistant chat messages.

    Raises:
        ValueError: If the example fields do not form a valid chat.

    Example:
        >>> example_to_messages(
        ...     Example(
        ...         id="1", task="grounded_qa", system="Use facts.",
        ...         input="What color?", output="Blue.",
        ...         source="test", split="train", meta={}
        ...     )
        ... )[0]["role"]
        'system'
    """
    if not example.system or not example.input or not example.output:
        raise ValueError("System, input, and output must be non-empty")

    return (
        {"role": "system", "content": example.system},
        {"role": "user", "content": example.input},
        {"role": "assistant", "content": example.output},
    )


def format_example(example: Example, tokenizer: ChatTokenizer) -> FormattedExample:
    """Render an example and mask every token before the assistant answer.

    Args:
        example: Validated record from the unified JSONL schema.
        tokenizer: Hugging Face-compatible tokenizer with chat-template support.

    Returns:
        A FormattedExample containing text, input IDs, and completion-only labels.

    Raises:
        TypeError: If chat-template rendering returns an unexpected token type.
        ValueError: If the full sequence does not start with the prompt sequence.

    Example:
        The returned labels use -100 for prompt/system tokens and the real
        answer token IDs for assistant tokens.
    """
    messages = example_to_messages(example)
    prompt_messages = messages[:-1]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not isinstance(text, str):
        raise TypeError("apply_chat_template must return text when tokenize=False")

    full_ids_result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    prompt_ids_result = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    if not isinstance(full_ids_result, list) or not isinstance(prompt_ids_result, list):
        raise TypeError("apply_chat_template must return a list of IDs when tokenize=True")

    full_ids = tuple(int(token_id) for token_id in full_ids_result)
    prompt_ids = tuple(int(token_id) for token_id in prompt_ids_result)

    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "Chat template did not produce a prompt prefix. "
            "Completion-only labels require consistent system/user rendering."
        )

    labels = tuple(
        -100 if position < len(prompt_ids) else token_id
        for position, token_id in enumerate(full_ids)
    )
    return FormattedExample(
        text=text,
        messages=messages,
        input_ids=full_ids,
        labels=labels,
    )


def decode_trained_tokens(
    formatted: FormattedExample,
    tokenizer: ChatTokenizer,
) -> str:
    """Decode only the tokens that can contribute to the training loss.

    Args:
        formatted: A formatted chat example with completion-only labels.
        tokenizer: Hugging Face-compatible tokenizer used to create the IDs.

    Returns:
        Text decoded from labels whose value is not -100.

    Raises:
        None.

    Example:
        >>> # Used in tests to assert that prompt tokens are excluded.
        ... True
        True
    """
    trained_ids = [token_id for token_id in formatted.labels if token_id != -100]
    return tokenizer.decode(trained_ids, skip_special_tokens=True)

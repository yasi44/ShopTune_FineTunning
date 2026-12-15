"""Tests for completion-only chat formatting.

Inputs:
    A small unified Example and a word-based fake chat tokenizer.

Outputs:
    Assertions that prompt tokens receive -100 labels and assistant tokens do not.
"""

from shoptune.data.schemas import Example
from shoptune.train.formatting import ChatMessage, decode_trained_tokens, format_example


class WordChatTokenizer:
    """Provide a deterministic word-level chat tokenizer for unit tests."""

    def apply_chat_template(
        self,
        messages: tuple[ChatMessage, ...] | list[ChatMessage],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **kwargs: object,
    ) -> str | list[int]:
        """Apply a simple test template without external model dependencies."""
        rendered_parts: list[str] = []
        for message in messages:
            rendered_parts.append(f"<{message['role']}>")
            rendered_parts.extend(message["content"].split())
        if add_generation_prompt:
            rendered_parts.append("<assistant>")

        rendered = " ".join(rendered_parts)
        if not tokenize:
            return rendered
        return [self._vocab_index(word) for word in rendered.split()]

    def decode(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode test token IDs back to words."""
        words = [self._vocab_word(token_id) for token_id in token_ids]
        if skip_special_tokens:
            words = [word for word in words if not word.startswith("<")]
        return " ".join(words)

    @staticmethod
    def _vocab_index(word: str) -> int:
        """Map a test word or marker to a stable token ID."""
        vocab = {
            "<system>": 0,
            "Use": 1,
            "facts": 2,
            "<user>": 3,
            "What": 4,
            "color": 5,
            "is": 6,
            "it": 7,
            "": 8,
            "<assistant>": 9,
            "Blue": 10,
            "cotton": 11,
        }
        return vocab[word]

    @staticmethod
    def _vocab_word(token_id: int) -> str:
        """Map a test token ID back to a word or marker."""
        vocab = {
            0: "<system>",
            1: "Use",
            2: "facts",
            3: "<user>",
            4: "What",
            5: "color",
            6: "is",
            7: "it",
            8: "",
            9: "<assistant>",
            10: "Blue",
            11: "cotton",
        }
        return vocab[token_id]


def test_format_example_masks_prompt_and_keeps_assistant_labels() -> None:
    """Verify that only the assistant response contributes to loss."""
    example = Example(
        id="test-1",
        task="grounded_qa",
        system="Use facts",
        input="What color is it",
        output="Blue cotton",
        source="unit-test",
        split="train",
        meta={},
    )
    tokenizer = WordChatTokenizer()

    formatted = format_example(example, tokenizer)
    prompt_length = len(
        tokenizer.apply_chat_template(
            formatted.messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
        )
    )

    assert all(label == -100 for label in formatted.labels[:prompt_length])
    assert all(label != -100 for label in formatted.labels[prompt_length:])
    assert decode_trained_tokens(formatted, tokenizer) == "Blue cotton"

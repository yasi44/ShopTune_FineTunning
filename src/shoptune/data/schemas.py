"""Define the shared JSONL record and task-output schemas.

This module provides the canonical Pydantic models used to validate normalized
records before any later data-processing step consumes them.

Inputs:
    Python values parsed from task examples or JSONL rows.

Outputs:
    Validated Example, ProductAttributes, and RelevanceLabel model instances.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

Task = Literal["attribute_extraction", "search_relevance", "grounded_qa"]
RelevanceCategory = Literal["exact", "substitute", "complement", "irrelevant"]


class Example(BaseModel):
    """Represent one example in ShopTune's unified JSONL data format.

    Args:
        id: Stable identifier for this example.
        task: Task name represented by the record.
        system: Fixed system prompt used for the task.
        input: User-facing task input.
        output: Expected task response.
        source: Dataset or process that produced the example.
        split: Dataset split, such as train, val, or test.
        meta: Additional source-specific metadata.

    Returns:
        A validated unified example record.

    Raises:
        pydantic.ValidationError: If a field is missing or has an invalid type.

    Example:
        >>> Example(
        ...     id="item-1",
        ...     task="grounded_qa",
        ...     system="Use only facts.",
        ...     input="What color is it?",
        ...     output="Blue.",
        ...     source="catalog",
        ...     split="train",
        ...     meta={},
        ... )
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    task: Task
    system: str
    input: str
    output: str
    source: str
    split: str
    meta: dict[str, Any]


class ProductAttributes(BaseModel):
    """Represent the JSON output schema for product attribute extraction.

    Args:
        brand: Brand present in the input, or None when absent.
        color: Color present in the input, or None when absent.
        material: Material present in the input, or None when absent.
        size: Size present in the input, or None when absent.
        category: Product category present in the input, or None when absent.
        extra: Additional extracted string attributes.

    Returns:
        A validated set of product attributes.

    Raises:
        pydantic.ValidationError: If required fields or value types are invalid.

    Example:
        >>> ProductAttributes(
        ...     brand="Acme", color=None, material="cotton", size=None,
        ...     category="shirt", extra={},
        ... )
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    brand: str | None
    color: str | None
    material: str | None
    size: str | None
    category: str | None
    extra: dict[str, str]


class RelevanceLabel(BaseModel):
    """Represent the JSON output schema for search relevance grading.

    Args:
        label: One of the four supported relevance categories.
        reason: Brief explanation containing no more than 25 whitespace-delimited words.

    Returns:
        A validated search relevance judgment.

    Raises:
        pydantic.ValidationError: If the label or reason is invalid.

    Example:
        >>> RelevanceLabel(label="exact", reason="Matches the requested product.")
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    label: RelevanceCategory
    reason: str

    @field_validator("reason")
    @classmethod
    def reason_has_at_most_25_words(cls, value: str) -> str:
        """Reject reasons exceeding the task's 25-word response limit.

        Args:
            value: Relevance reason to validate.

        Returns:
            The unchanged reason when it satisfies the word limit.

        Raises:
            ValueError: If the reason contains more than 25 words.

        Example:
            >>> RelevanceLabel(label="exact", reason="A short reason.")
            RelevanceLabel(label='exact', reason='A short reason.')
        """
        if len(value.split()) > 25:
            raise ValueError("reason must contain at most 25 words")
        return value

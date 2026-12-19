"""Validated request and response models for the ShopTune HTTP API."""

from pydantic import BaseModel, ConfigDict, Field


class ExtractAttributesRequest(BaseModel):
    """Input text from which product attributes should be extracted."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20_000, examples=["Acme cotton shirt, blue, size M"])


class ExtractAttributesResponse(BaseModel):
    """Structured product attributes extracted from the supplied text."""

    brand: str | None
    color: str | None
    material: str | None
    size: str | None
    category: str | None
    extra: dict[str, str]
    suspicious_input: bool = False
    fallback_used: bool = False


class BatchExtractAttributesRequest(BaseModel):
    """Bounded list of independent product texts for parallel extraction."""

    model_config = ConfigDict(extra="forbid")

    products: list[ExtractAttributesRequest] = Field(
        min_length=1,
        max_length=100,
        examples=[[{"text": "Acme blue cotton shirt"}, {"text": "Leather wallet"}]],
    )


class BatchExtractAttributesItem(BaseModel):
    """One successful or failed result in a batch response."""

    index: int
    attributes: ExtractAttributesResponse | None = None
    error: str | None = None
    cache_status: str
    suspicious_input: bool = False
    fallback_used: bool = False


class BatchExtractAttributesResponse(BaseModel):
    """Per-item results preserving the submitted product order."""

    results: list[BatchExtractAttributesItem]


class GradeRelevanceRequest(BaseModel):
    """Search query and candidate product text to compare."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4_000, examples=["blue cotton shirt"])
    product: str = Field(min_length=1, max_length=20_000, examples=["Acme blue cotton tee"])


class GradeRelevanceResponse(BaseModel):
    """Relevance category and its short justification."""

    label: str
    reason: str
    suspicious_input: bool = False
    fallback_used: bool = False


class AnswerQuestionRequest(BaseModel):
    """Question about a catalog product, with a bounded retrieval size."""

    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(min_length=1, max_length=256, examples=["SKU-123"])
    question: str = Field(min_length=1, max_length=4_000, examples=["What material is it?"])
    top_k: int = Field(default=5, ge=1, le=20, examples=[5])


class AnswerQuestionResponse(BaseModel):
    """Grounded answer and IDs of the product facts used as citations."""

    answer: str = Field(max_length=20_000)
    fact_ids: list[str]
    suspicious_input: bool = False
    fallback_used: bool = False


class HealthResponse(BaseModel):
    """Basic process liveness response."""

    status: str = "ok"

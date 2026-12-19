"""FastAPI application for ShopTune inference and catalog-grounded answers."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Annotated, Any, Protocol
from uuid import uuid4

import structlog
from fastapi import Depends, FastAPI, Request

from shoptune.api import retrieval
from shoptune.api.schemas import (
    AnswerQuestionRequest,
    AnswerQuestionResponse,
    ExtractAttributesRequest,
    ExtractAttributesResponse,
    GradeRelevanceRequest,
    GradeRelevanceResponse,
    HealthResponse,
)
from shoptune.data.schemas import ProductAttributes, RelevanceLabel
from shoptune.serve.client import ShopTuneClient
from shoptune.utils.config import load_config
from shoptune.utils.logging import configure_logging


class ModelClient(Protocol):
    """The task-aware model surface required by the route handlers."""

    def generate(self, task: Any, prompt: str) -> Any: ...


Retriever = Callable[[str, str, int], list[dict[str, Any]]]
logger = structlog.get_logger("shoptune.api")


def get_model_client() -> ModelClient:
    """Build the configured OpenAI-compatible ShopTune client on demand."""
    config = load_config()
    api_base = os.getenv("SHOPTUNE_API_BASE")
    if api_base:
        config.model.api_base = api_base
    model_name = os.getenv("SHOPTUNE_MODEL_NAME")
    if model_name:
        config.model.name = model_name
    return ShopTuneClient(config)


def get_retriever() -> Retriever:
    """Return the catalog fact retrieval function, resolved lazily per request."""
    database_url = os.getenv("DATABASE_URL")

    def retrieve(product_id: str, question: str, k: int) -> list[dict[str, Any]]:
        return retrieval.get_facts(product_id, question, k, database_url=database_url)

    return retrieve


configure_logging()
app = FastAPI(title="ShopTune API", version="0.1.0")


@app.middleware("http")
async def add_request_id(request: Request, call_next: Callable[..., Any]) -> Any:
    """Bind a request ID to each structured log record and echo it to callers."""
    from structlog.contextvars import bind_contextvars, clear_contextvars

    request_id = request.headers.get("X-Request-ID", "").strip() or str(uuid4())
    if len(request_id) > 128:
        request_id = str(uuid4())
    clear_contextvars()
    bind_contextvars(request_id=request_id)
    logger.info("request_started", method=request.method, path=request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed")
        clear_contextvars()
        raise
    response.headers["X-Request-ID"] = request_id
    logger.info("request_finished", status_code=response.status_code)
    clear_contextvars()
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report process liveness without initializing model or database clients."""
    return HealthResponse()


@app.post("/v1/extract-attributes", response_model=ExtractAttributesResponse)
def extract_attributes(
    body: ExtractAttributesRequest,
    client: Annotated[ModelClient, Depends(get_model_client)],
) -> ExtractAttributesResponse:
    """Extract a schema-validated attribute set from product text."""
    result = client.generate(
        "A", f"Extract product attributes as JSON from this text:\n{body.text}"
    )
    if isinstance(result, ProductAttributes):
        result = result.model_dump()
    return ExtractAttributesResponse.model_validate(result)


@app.post("/v1/grade-relevance", response_model=GradeRelevanceResponse)
def grade_relevance(
    body: GradeRelevanceRequest,
    client: Annotated[ModelClient, Depends(get_model_client)],
) -> GradeRelevanceResponse:
    """Classify how well a candidate product matches a search query."""
    prompt = f"Query:\n{body.query}\n\nCandidate product:\n{body.product}"
    result = client.generate("B", prompt)
    if isinstance(result, RelevanceLabel):
        result = result.model_dump()
    return GradeRelevanceResponse.model_validate(result)


@app.post("/v1/answer-question", response_model=AnswerQuestionResponse)
def answer_question(
    body: AnswerQuestionRequest,
    client: Annotated[ModelClient, Depends(get_model_client)],
    retrieve: Annotated[Retriever, Depends(get_retriever)],
) -> AnswerQuestionResponse:
    """Retrieve supporting product facts and answer with their citation IDs."""
    facts = retrieve(body.product_id, body.question, body.top_k)
    fact_ids = [str(fact["fact_id"]) for fact in facts if fact.get("fact_id") is not None]
    if not facts:
        return AnswerQuestionResponse(
            answer="I don't have product information available to answer that question.",
            fact_ids=[],
        )
    evidence = "\n".join(f"[{fact['fact_id']}] {fact['text']}" for fact in facts)
    prompt = (
        "Answer using only the product facts below. If they do not support an answer, say so. "
        "Do not invent details.\n\n"
        f"Product ID: {body.product_id}\nQuestion: {body.question}\n\nFacts:\n{evidence}"
    )
    answer = client.generate("C", prompt)
    return AnswerQuestionResponse(answer=str(answer), fact_ids=fact_ids)

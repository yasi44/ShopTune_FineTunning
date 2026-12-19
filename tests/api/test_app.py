"""Route tests with injected model and retrieval fakes."""

from fastapi.testclient import TestClient

from shoptune.api.app import app, get_model_client, get_retriever
from shoptune.data.schemas import ProductAttributes, RelevanceLabel


class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, task, prompt):
        self.calls.append((task, prompt))
        if task == "A":
            return ProductAttributes(
                brand="Acme", color="blue", material="cotton", size="M", category="shirt", extra={}
            )
        if task == "B":
            return RelevanceLabel(label="exact", reason="Matches product type and color.")
        return "It is made of cotton."


def setup_client(retriever):
    client = FakeClient()
    app.dependency_overrides[get_model_client] = lambda: client
    app.dependency_overrides[get_retriever] = lambda: retriever
    return client, TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()


def test_extract_and_grade_valid_requests_include_request_ids():
    client, http = setup_client(lambda *_args: [])
    extract = http.post(
        "/v1/extract-attributes",
        json={"text": "Acme blue cotton shirt, size M"},
        headers={"X-Request-ID": "req-test-1"},
    )
    assert extract.status_code == 200
    assert extract.json()["brand"] == "Acme"
    assert extract.headers["X-Request-ID"] == "req-test-1"

    grade = http.post(
        "/v1/grade-relevance", json={"query": "blue shirt", "product": "Acme blue shirt"}
    )
    assert grade.status_code == 200
    assert grade.json()["label"] == "exact"
    assert grade.headers.get("X-Request-ID")
    assert [call[0] for call in client.calls] == ["A", "B"]


def test_answer_question_returns_retrieved_fact_citations():
    facts = [{"fact_id": "fact-material", "text": "material: cotton", "similarity": 0.9}]
    client, http = setup_client(lambda product_id, question, k: facts)
    response = http.post(
        "/v1/answer-question",
        json={"product_id": "SKU-1", "question": "What material is it?", "top_k": 3},
    )
    assert response.status_code == 200
    assert response.json() == {"answer": "It is made of cotton.", "fact_ids": ["fact-material"]}
    assert "material: cotton" in client.calls[0][1]


def test_answer_question_with_no_facts_returns_empty_citations_without_model_call():
    client, http = setup_client(lambda *_args: [])
    response = http.post(
        "/v1/answer-question", json={"product_id": "unknown", "question": "What color?"}
    )
    assert response.status_code == 200
    assert response.json()["fact_ids"] == []
    assert "don't have product information" in response.json()["answer"]
    assert client.calls == []


def test_invalid_request_bodies_return_422():
    _, http = setup_client(lambda *_args: [])
    invalid_bodies = [
        ("/v1/extract-attributes", {"text": ""}),
        ("/v1/grade-relevance", {"query": "", "product": "shirt"}),
        ("/v1/answer-question", {"product_id": "sku", "question": "color?", "top_k": 21}),
    ]
    for path, body in invalid_bodies:
        assert http.post(path, json=body).status_code == 422

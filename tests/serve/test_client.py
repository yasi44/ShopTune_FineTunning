"""Tests for task aware structured generation through a mocked endpoint."""

import pytest
from omegaconf import OmegaConf

from shoptune.data.schemas import ProductAttributes, RelevanceLabel
from shoptune.serve import client as client_module
from shoptune.serve.client import ShopTuneClient


class MockModel:
    def __init__(self, _config):
        self.response = ""
        self.calls = []

    def generate_chat(self, conversations, **kwargs):
        self.calls.append((conversations, kwargs))
        return [self.response]


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setattr(client_module, "OpenAICompatModel", MockModel)
    return ShopTuneClient(OmegaConf.create({}))


def test_task_a_sends_schema_and_validates_response(make_client):
    make_client.model.response = (
        '{"brand":"Acme","color":null,"material":null,"size":null,"category":"shirt","extra":{}}'
    )
    result = make_client.generate("A", "Extract the attributes")
    assert isinstance(result, ProductAttributes)
    _, kwargs = make_client.model.calls[0]
    assert (
        kwargs["extra_body"]["structured_outputs"]["json"] == ProductAttributes.model_json_schema()
    )


def test_task_b_sends_schema_and_validates_response(make_client):
    make_client.model.response = '{"label":"exact","reason":"Matches the requested item."}'
    result = make_client.generate("B", "Grade relevance")
    assert result == RelevanceLabel(label="exact", reason="Matches the requested item.")
    assert (
        make_client.model.calls[0][1]["extra_body"]["structured_outputs"]["json"]
        == RelevanceLabel.model_json_schema()
    )


def test_task_c_is_plain_text(make_client):
    make_client.model.response = "It is made of cotton."
    assert make_client.generate("C", "What material is it?") == "It is made of cotton."
    assert make_client.model.calls[0][1] == {}


def test_invalid_task_a_response_raises(make_client):
    make_client.model.response = '{"unexpected":true}'
    with pytest.raises(ValueError, match="invalid Task A JSON"):
        make_client.generate("A", "Extract")

"""Tests for parsing structured evaluation model responses."""

import pytest

from shoptune.data.schemas import ProductAttributes, RelevanceLabel
from shoptune.eval.parsing import parse_model_output


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        (
            '{"brand":"Acme","color":null,"material":"cotton","size":null,'
            '"category":"shirt","extra":{}}',
            ProductAttributes,
        ),
        (
            '```json\n{"label":"exact","reason":"Matches the requested product."}\n```',
            RelevanceLabel,
        ),
        (
            'The result is: {"label":"substitute","reason":"A similar product."} Done.',
            RelevanceLabel,
        ),
    ],
)
def test_parses_valid_json_in_supported_formats(
    raw_text: str,
    expected: type[ProductAttributes] | type[RelevanceLabel],
) -> None:
    parsed, error = parse_model_output(raw_text, expected)

    assert isinstance(parsed, expected)
    assert error is None


def test_reports_broken_json() -> None:
    parsed, error = parse_model_output('{"label": "exact",', RelevanceLabel)

    assert parsed is None
    assert error is not None
    assert error.startswith("Invalid JSON:")


def test_reports_wrong_schema() -> None:
    parsed, error = parse_model_output(
        '{"label":"not-a-label","reason":"No match."}',
        RelevanceLabel,
    )

    assert parsed is None
    assert error is not None
    assert "label" in error

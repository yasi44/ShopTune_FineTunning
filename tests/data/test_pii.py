"""Tests for PII redaction in Example and catalog text.

Inputs:
    Hand-written examples with identifiable strings and product-number lookalikes.

Outputs:
    Assertions for typed redaction, Task A consistency, and per-type reports.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from shoptune.data import pii
from shoptune.data.io import read_jsonl, write_jsonl
from shoptune.data.schemas import Example, Task


def _example(
    task: Task,
    input_text: str,
    output: str,
) -> Example:
    """Create an Example with the supplied task input and output.

    Args:
        task: ShopTune task represented by the record.
        input_text: Raw task input, plain text or JSON text.
        output: Serialized task output.

    Returns:
        A validated Example model.

    Raises:
        pydantic.ValidationError: If base Example fields are invalid.

    Example:
        >>> row = _example("search_relevance", "A product", "{}")
    """
    return Example(
        id="item-1",
        task=task,
        system="Answer carefully.",
        input=input_text,
        output=output,
        source="test",
        split="train",
        meta={"product_id": "ASIN-1234567890"},
    )


def test_scrubs_email_phone_and_street_address_with_typed_placeholders():
    """Redact common PII formats and count matches by category.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If PII remains or its type count is wrong.

    Example:
        See test implementation.
    """
    row = _example(
        task="search_relevance",
        input_text=json.dumps(
            {
                "details": (
                    "Contact jane@example.com, call (415) 555-2671, or visit 221B Baker Street."
                )
            }
        ),
        output=json.dumps({"label": "exact", "reason": "Matches the query."}),
    )

    scrubbed, counts = pii.scrub_examples([row], analyzer=None)
    scrubbed_input = json.loads(scrubbed[0].input)["details"]

    assert "jane@example.com" not in scrubbed_input
    assert "<EMAIL>" in scrubbed_input
    assert "<PHONE>" in scrubbed_input
    assert "<ADDRESS>" in scrubbed_input
    assert counts["email"] == 1
    assert counts["phone"] == 1
    assert counts["address"] == 1
    assert scrubbed[0].meta["product_id"] == "ASIN-1234567890"


def test_task_a_output_only_redacts_pii_also_found_in_its_input():
    """Keep Task A input/output consistent without scrubbing output-only PII.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If unrelated output text is altered or shared PII remains.

    Example:
        See test implementation.
    """
    input_text = json.dumps({"description": "Email jane@example.com or call 415-555-2671."})
    output = json.dumps(
        {
            "brand": "jane@example.com",
            "color": None,
            "material": None,
            "size": None,
            "category": None,
            "extra": {
                "contact_phone": "415-555-2671",
                "other_contact": "private@example.net",
            },
        }
    )

    scrubbed, counts = pii.scrub_examples(
        [_example("attribute_extraction", input_text, output)],
        analyzer=None,
    )
    scrubbed_output = json.loads(scrubbed[0].output)

    assert scrubbed_output["brand"] == "<EMAIL>"
    assert scrubbed_output["extra"]["contact_phone"] == "<PHONE>"
    assert scrubbed_output["extra"]["other_contact"] == "private@example.net"
    assert counts["email"] == 2
    assert counts["phone"] == 2


def test_product_model_numbers_and_dimensions_are_not_scrubbed():
    """Avoid treating model numbers or product dimensions as phone numbers.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If product identifiers or dimensions are redacted.

    Example:
        See test implementation.
    """
    input_text = "Model number: 123-456-7890; Dimensions: 12 x 34 x 56 inches; SKU AB-12345."
    row = _example(
        "search_relevance",
        input_text,
        json.dumps({"label": "exact", "reason": "Matches the query."}),
    )

    scrubbed, counts = pii.scrub_examples([row], analyzer=None)

    assert scrubbed[0].input == input_text
    assert sum(counts.values()) == 0


def test_presidio_results_are_added_to_regex_detection():
    """Use optional analyzer spans in addition to the always-on regex rules.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a Presidio-only address span is not redacted.

    Example:
        See test implementation.
    """

    class FakeAnalyzer:
        """Return one deterministic address span for integration testing.

        Args:
            None.

        Returns:
            A fake analyzer implementing the subset used by the PII module.

        Raises:
            None.

        Example:
            See test implementation.
        """

        def analyze(
            self,
            text: str,
            language: str,
            entities: list[str],
        ) -> list[Any]:
            """Return a known address result independent of external models.

            Args:
                text: Text analyzed.
                language: Requested language.
                entities: Requested entity types.

            Returns:
                A list containing the fake result if the target phrase occurs.

            Raises:
                None.

            Example:
                See test implementation.
            """
            assert language == "en"
            assert "ADDRESS" in entities
            start = text.find("private location")
            if start == -1:
                return []
            return [
                SimpleNamespace(
                    start=start,
                    end=start + len("private location"),
                    entity_type="ADDRESS",
                )
            ]

    row = _example(
        "search_relevance",
        "Delivery note: private location",
        json.dumps({"label": "exact", "reason": "Matches the query."}),
    )

    scrubbed, counts = pii.scrub_examples([row], analyzer=FakeAnalyzer())

    assert "<ADDRESS>" in scrubbed[0].input
    assert counts["address"] == 1


def test_scrub_files_writes_jsonl_and_per_type_report(tmp_path: Path):
    """Scrub examples and catalog facts and persist aggregate counts.

    Args:
        tmp_path: Temporary directory used for source and destination files.

    Returns:
        None.

    Raises:
        AssertionError: If outputs or report counts are incorrect.

    Example:
        See test implementation.
    """
    examples_path = tmp_path / "cleaned.jsonl"
    catalog_path = tmp_path / "catalog.jsonl"
    examples_output_path = tmp_path / "pii_scrubbed.jsonl"
    catalog_output_path = tmp_path / "catalog_pii_scrubbed.jsonl"
    report_path = tmp_path / "reports" / "pii_report.json"
    write_jsonl(
        examples_path,
        [
            _example(
                "search_relevance",
                json.dumps({"contact": "jane@example.com"}),
                json.dumps({"label": "exact", "reason": "Matches the query."}),
            )
        ],
    )
    catalog_path.write_text(
        json.dumps(
            {
                "product_id": "ASIN-1234567890",
                "facts": "Call 415-555-2671 at 221B Baker Street.",
                "source": "test",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = pii.scrub_files(
        examples_path,
        catalog_path,
        examples_output_path,
        catalog_output_path,
        report_path,
        analyzer=None,
    )
    scrubbed_catalog = json.loads(catalog_output_path.read_text(encoding="utf-8").splitlines()[0])

    assert len(read_jsonl(examples_output_path)) == 1
    assert scrubbed_catalog["product_id"] == "ASIN-1234567890"
    assert "<PHONE>" in scrubbed_catalog["facts"]
    assert "<ADDRESS>" in scrubbed_catalog["facts"]
    assert report["scrubbed_values"] == {"email": 1, "phone": 1, "address": 1}
    assert json.loads(report_path.read_text(encoding="utf-8")) == report

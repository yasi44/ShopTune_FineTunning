"""Tests for generated data cards and PNG summary charts.

Inputs:
    Small processed split files and source-license manifests.

Outputs:
    Assertions for expected card sections, copied card links, and PNG outputs.
"""

import json
from pathlib import Path

from shoptune.data.io import write_jsonl
from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel, Task
from shoptune.data.stats import CHART_FILENAMES, generate_data_card


def _example(
    example_id: str,
    task: Task,
    split: str,
    output: str,
) -> Example:
    """Create a small processed example for stats tests.

    Args:
        example_id: Stable example identifier.
        task: Task represented by the record.
        split: Destination split for the record.
        output: Serialized target output.

    Returns:
        A validated Example model.

    Raises:
        pydantic.ValidationError: If base Example fields are invalid.

    Example:
        >>> row = _example("a-1", "attribute_extraction", "train", "{}")
    """
    return Example(
        id=example_id,
        task=task,
        system="Test system.",
        input=json.dumps({"product_title": f"Sample product {example_id}"}),
        output=output,
        source="sample-source",
        split=split,
        meta={"product_id": example_id},
    )


def test_generate_data_card_writes_expected_sections_and_png_charts(tmp_path: Path) -> None:
    """Generate all card sections, report charts, and a root-linked copy.

    Args:
        tmp_path: Temporary repository-like structure for test inputs and outputs.

    Returns:
        None.

    Raises:
        AssertionError: If the card sections, copied content, or charts are missing.

    Example:
        See test implementation.
    """
    processed_dir = tmp_path / "data" / "processed"
    raw_dir = tmp_path / "data" / "raw"
    report_dir = tmp_path / "data" / "reports"
    root_card_path = tmp_path / "DATA_CARD.md"
    source_dir = raw_dir / "sample"
    source_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    (source_dir / "SOURCE.json").write_text(
        json.dumps(
            {
                "source": "sample-source",
                "url": "https://example.test/dataset",
                "license": "CC-BY-4.0",
            }
        ),
        encoding="utf-8",
    )

    attribute_output = ProductAttributes(
        brand="Acme",
        color=None,
        material="cotton",
        size=None,
        category="shirt",
        extra={},
    ).model_dump_json()
    examples_by_split = {
        "train": [
            _example("a-1", "attribute_extraction", "train", attribute_output),
            _example(
                "b-1",
                "search_relevance",
                "train",
                RelevanceLabel(label="exact", reason="").model_dump_json(),
            ),
            _example(
                "c-1",
                "grounded_qa",
                "train",
                "I don't have that information for this product.",
            ),
        ],
        "val": [
            _example(
                "a-2",
                "attribute_extraction",
                "val",
                ProductAttributes(
                    brand=None,
                    color="blue",
                    material=None,
                    size=None,
                    category=None,
                    extra={},
                ).model_dump_json(),
            ),
            _example(
                "b-2",
                "search_relevance",
                "val",
                RelevanceLabel(label="substitute", reason="").model_dump_json(),
            ),
            _example("c-2", "grounded_qa", "val", "It is blue."),
        ],
        "test": [
            _example(
                "b-3",
                "search_relevance",
                "test",
                RelevanceLabel(label="complement", reason="").model_dump_json(),
            ),
            _example(
                "b-4",
                "search_relevance",
                "test",
                RelevanceLabel(label="irrelevant", reason="").model_dump_json(),
            ),
        ],
    }
    for split, examples in examples_by_split.items():
        write_jsonl(processed_dir / f"{split}.jsonl", examples)

    stats = generate_data_card(processed_dir, raw_dir, report_dir, root_card_path)

    report_card = (report_dir / "data_card.md").read_text(encoding="utf-8")
    root_card = root_card_path.read_text(encoding="utf-8")
    expected_sections = (
        "# ShopTune Data Card",
        "## Dataset summary",
        "## Counts per task and split",
        "## Task B label distribution",
        "## Input length histograms",
        "## Task A attribute coverage",
        "## Sources and licenses",
        "## Known biases and limitations",
    )
    assert all(section in report_card for section in expected_sections)
    assert "CC-BY-4.0" in report_card
    assert "Task C: **2** examples" in report_card
    assert "**50.0%** unanswerable" in report_card
    assert stats.total_examples == 8
    assert stats.task_c_unanswerable_count == 1
    assert "](data/reports/task_split_counts.png)" in root_card
    for filename in CHART_FILENAMES:
        chart = report_dir / filename
        assert chart.is_file()
        assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

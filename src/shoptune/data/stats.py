"""Summarize processed datasets and generate a data card with charts.

Inputs:
    Processed train/validation/test JSONL files and raw-source SOURCE.json files.

Outputs:
    A Markdown data card, a root-level copy, and PNG summary charts.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Literal

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import typer
from pydantic import ValidationError

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import (
    ProductAttributes,
    RelevanceCategory,
    RelevanceLabel,
    Task,
)
from shoptune.eval.metrics_qa import REFUSAL_TEXT
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger

SplitName = Literal["train", "val", "test"]
SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
TASKS: tuple[Task, ...] = ("attribute_extraction", "search_relevance", "grounded_qa")
RELEVANCE_LABELS: tuple[RelevanceCategory, ...] = (
    "exact",
    "substitute",
    "complement",
    "irrelevant",
)
ATTRIBUTE_NAMES: tuple[str, ...] = ("brand", "color", "material", "size", "category", "extra")
CHART_FILENAMES = (
    "task_split_counts.png",
    "task_b_label_distribution.png",
    "input_length_histograms.png",
    "task_a_attribute_coverage.png",
)
TASK_TITLES: dict[Task, str] = {
    "attribute_extraction": "Task A — Attribute extraction",
    "search_relevance": "Task B — Search relevance",
    "grounded_qa": "Task C — Grounded QA",
}
LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class SourceManifest:
    """Source and license details captured by a downloader.

    Args:
        source: Source identifier recorded in SOURCE.json.
        license: License description recorded in SOURCE.json.
        url: Dataset or source URL recorded in SOURCE.json.
        manifest_path: Manifest location relative to the raw data directory.

    Returns:
        An immutable summary of one source manifest.

    Raises:
        None.

    Example:
        >>> SourceManifest("esci", "Apache-2.0", "https://example.test", "esci/SOURCE.json")
    """

    source: str
    license: str
    url: str
    manifest_path: str


@dataclass(frozen=True)
class DatasetStats:
    """Hold dataset counts and distributions used in the generated card.

    Args:
        counts_by_task_split: Example counts for every task and split.
        label_counts: Task B label counts, including labels with zero examples.
        input_lengths: Character lengths of serialized inputs by task.
        attribute_counts: Non-null Task A attribute counts.
        task_a_total: Number of Task A examples used for coverage percentages.
        sources: Source manifests discovered under the raw data directory.

    Returns:
        An immutable set of statistics for rendering and plotting.

    Raises:
        None.

    Example:
        >>> stats.total_examples
        500
    """

    counts_by_task_split: dict[Task, dict[SplitName, int]]
    label_counts: dict[RelevanceCategory, int]
    input_lengths: dict[Task, list[int]]
    attribute_counts: dict[str, int]
    task_a_total: int
    sources: list[SourceManifest]
    task_c_unanswerable_count: int = 0

    @property
    def total_examples(self) -> int:
        """Return the number of examples across all configured splits.

        Args:
            None.

        Returns:
            Sum of rows across tasks and splits.

        Raises:
            None.

        Example:
            >>> stats.total_examples
            500
        """
        return sum(
            count
            for task_counts in self.counts_by_task_split.values()
            for count in task_counts.values()
        )


def _read_source_manifests(raw_dir: Path) -> list[SourceManifest]:
    """Load source and license metadata from every SOURCE.json file.

    Args:
        raw_dir: Root directory containing downloaded source files.

    Returns:
        Source manifests sorted by source name and manifest path.

    Raises:
        FileNotFoundError: If no SOURCE.json manifests exist below raw_dir.
        ValueError: If a manifest is invalid JSON or lacks a source identifier.
        OSError: If a manifest cannot be read.

    Example:
        >>> manifests = _read_source_manifests(Path("data/raw"))
    """
    manifest_paths = sorted(raw_dir.rglob("SOURCE.json"))
    if not manifest_paths:
        raise FileNotFoundError(f"No SOURCE.json manifests found under {raw_dir}")

    manifests: list[SourceManifest] = []
    for path in manifest_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a JSON object")
        source = payload.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{path} must contain a non-empty 'source' value")
        license_name = payload.get("license")
        url = payload.get("url")
        manifests.append(
            SourceManifest(
                source=source.strip(),
                license=(
                    license_name.strip()
                    if isinstance(license_name, str) and license_name.strip()
                    else "Not specified in SOURCE.json"
                ),
                url=url.strip() if isinstance(url, str) and url.strip() else "Not specified",
                manifest_path=path.relative_to(raw_dir).as_posix(),
            )
        )
    return sorted(manifests, key=lambda manifest: (manifest.source, manifest.manifest_path))


def collect_dataset_stats(processed_dir: Path, raw_dir: Path) -> DatasetStats:
    """Read processed splits and calculate the data-card statistics.

    Args:
        processed_dir: Directory containing train/val/test JSONL files.
        raw_dir: Directory containing source SOURCE.json files.

    Returns:
        Counts, label distribution, input lengths, attribute coverage, and sources.

    Raises:
        FileNotFoundError: If a required split or source manifest is missing.
        ValueError: If split labels or task outputs are invalid.
        OSError: If input files cannot be read.

    Example:
        >>> stats = collect_dataset_stats(Path("data/processed"), Path("data/raw"))
    """
    counts_by_task_split: dict[Task, dict[SplitName, int]] = {
        task: {split: 0 for split in SPLITS} for task in TASKS
    }
    input_lengths: dict[Task, list[int]] = {task: [] for task in TASKS}
    label_counts: Counter[RelevanceCategory] = Counter({label: 0 for label in RELEVANCE_LABELS})
    attribute_counts = {attribute: 0 for attribute in ATTRIBUTE_NAMES}
    task_a_total = 0
    task_c_unanswerable_count = 0

    for split in SPLITS:
        split_path = processed_dir / f"{split}.jsonl"
        examples = read_jsonl(split_path)
        for example in examples:
            if example.split != split:
                raise ValueError(
                    f"{split_path}: example {example.id!r} records split "
                    f"{example.split!r}, expected {split!r}"
                )
            counts_by_task_split[example.task][split] += 1
            input_lengths[example.task].append(len(example.input))

            if example.task == "attribute_extraction":
                task_a_total += 1
                try:
                    attributes = ProductAttributes.model_validate_json(example.output)
                except ValidationError as error:
                    raise ValueError(
                        f"Example {example.id!r} has an invalid Task A output"
                    ) from error
                attribute_values: dict[str, object] = {
                    "brand": attributes.brand,
                    "color": attributes.color,
                    "material": attributes.material,
                    "size": attributes.size,
                    "category": attributes.category,
                    "extra": attributes.extra,
                }
                for attribute, value in attribute_values.items():
                    present = bool(value) if attribute == "extra" else value is not None
                    if present:
                        attribute_counts[attribute] += 1
            elif example.task == "search_relevance":
                try:
                    label = RelevanceLabel.model_validate_json(example.output).label
                except ValidationError as error:
                    raise ValueError(
                        f"Example {example.id!r} has an invalid Task B output"
                    ) from error
                label_counts[label] += 1
            elif example.task == "grounded_qa":
                if example.output == REFUSAL_TEXT:
                    task_c_unanswerable_count += 1

    return DatasetStats(
        counts_by_task_split=counts_by_task_split,
        label_counts=dict(label_counts),
        input_lengths=input_lengths,
        attribute_counts=attribute_counts,
        task_a_total=task_a_total,
        sources=_read_source_manifests(raw_dir),
        task_c_unanswerable_count=task_c_unanswerable_count,
    )


def _write_charts(stats: DatasetStats, report_dir: Path) -> None:
    """Write all PNG summaries to the report directory.

    Args:
        stats: Dataset statistics to visualize.
        report_dir: Destination for PNG chart files.

    Returns:
        None.

    Raises:
        OSError: If a chart cannot be written.

    Example:
        >>> _write_charts(stats, Path("data/reports"))
    """
    positions = list(range(len(TASKS)))
    width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5))
    for offset, split in enumerate(SPLITS):
        counts = [stats.counts_by_task_split[task][split] for task in TASKS]
        x_positions = [position + (offset - 1) * width for position in positions]
        axis.bar(x_positions, counts, width=width, label=split.title())
    axis.set_xticks(positions, [TASK_TITLES[task] for task in TASKS])
    axis.set_ylabel("Examples")
    axis.set_title("Example counts by task and split")
    axis.legend()
    figure.tight_layout()
    figure.savefig(report_dir / CHART_FILENAMES[0], dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    label_values = [stats.label_counts[label] for label in RELEVANCE_LABELS]
    axis.bar(list(RELEVANCE_LABELS), label_values, color="#4472C4")
    axis.set_ylabel("Examples")
    axis.set_title("Task B label distribution")
    figure.tight_layout()
    figure.savefig(report_dir / CHART_FILENAMES[1], dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    plotted_tasks = 0
    for task in TASKS:
        lengths = stats.input_lengths[task]
        if lengths:
            axis.hist(lengths, bins=20, alpha=0.55, label=TASK_TITLES[task])
            plotted_tasks += 1
    if plotted_tasks:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No examples", ha="center", va="center")
    axis.set_xlabel("Input length (characters)")
    axis.set_ylabel("Examples")
    axis.set_title("Input length distributions")
    figure.tight_layout()
    figure.savefig(report_dir / CHART_FILENAMES[2], dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    coverage = [
        100 * stats.attribute_counts[name] / stats.task_a_total if stats.task_a_total else 0
        for name in ATTRIBUTE_NAMES
    ]
    axis.bar(list(ATTRIBUTE_NAMES), coverage, color="#70AD47")
    axis.set_ylim(0, 100)
    axis.set_ylabel("Task A examples (%)")
    axis.set_title("Task A attribute coverage")
    figure.tight_layout()
    figure.savefig(report_dir / CHART_FILENAMES[3], dpi=150)
    plt.close(figure)


def _markdown_cell(value: str) -> str:
    """Escape source metadata for a Markdown table cell.

    Args:
        value: Source metadata text.

    Returns:
        Single-line table-safe text.

    Raises:
        None.

    Example:
        >>> _markdown_cell("A | B")
        'A \\\\| B'
    """
    return value.replace("|", r"\|").replace("\r", " ").replace("\n", " ").strip()


def _percentage(part: int, total: int) -> float:
    """Return a percentage, treating an empty population as zero.

    Args:
        part: Count within the population.
        total: Population size.

    Returns:
        Percentage from 0 to 100.

    Raises:
        None.

    Example:
        >>> _percentage(1, 4)
        25.0
    """
    return 100 * part / total if total else 0.0


def _render_data_card(stats: DatasetStats, chart_prefix: str) -> str:
    """Render a complete Markdown data card for the requested link base.

    Args:
        stats: Dataset statistics and source information.
        chart_prefix: Relative path prefix used for chart links.

    Returns:
        Markdown content for the generated data card.

    Raises:
        None.

    Example:
        >>> "# ShopTune Data Card" in _render_data_card(stats, "")
        True
    """
    task_rows = [
        "| "
        + " | ".join(
            [
                _markdown_cell(TASK_TITLES[task]),
                *(str(stats.counts_by_task_split[task][split]) for split in SPLITS),
                str(sum(stats.counts_by_task_split[task].values())),
            ]
        )
        + " |"
        for task in TASKS
    ]
    split_totals = [
        sum(stats.counts_by_task_split[task][split] for task in TASKS) for split in SPLITS
    ]
    task_rows.append(
        "| Total | "
        + " | ".join([*(str(total) for total in split_totals), str(stats.total_examples)])
        + " |"
    )

    task_b_total = sum(stats.label_counts.values())
    task_c_total = sum(stats.counts_by_task_split["grounded_qa"].values())
    task_c_unanswerable_ratio = (
        stats.task_c_unanswerable_count / task_c_total if task_c_total else 0.0
    )
    label_rows = [
        f"| {label} | {stats.label_counts[label]} | "
        f"{_percentage(stats.label_counts[label], task_b_total):.1f}% |"
        for label in RELEVANCE_LABELS
    ]
    attribute_rows = [
        f"| {attribute} | {stats.attribute_counts[attribute]} | "
        f"{_percentage(stats.attribute_counts[attribute], stats.task_a_total):.1f}% |"
        for attribute in ATTRIBUTE_NAMES
    ]
    source_rows = [
        "| "
        + " | ".join(
            _markdown_cell(value)
            for value in (
                source.source,
                source.license,
                source.url,
                source.manifest_path,
            )
        )
        + " |"
        for source in stats.sources
    ]
    chart_links = [
        f"![{description}]({chart_prefix}{filename})"
        for description, filename in zip(
            (
                "Example counts by task and split",
                "Task B label distribution",
                "Input length histograms by task",
                "Task A attribute coverage",
            ),
            CHART_FILENAMES,
            strict=True,
        )
    ]
    length_summary = []
    for task in TASKS:
        lengths = stats.input_lengths[task]
        if lengths:
            ordered_lengths = sorted(lengths)
            median_length = median(ordered_lengths)
            length_summary.append(
                f"| {TASK_TITLES[task]} | {len(lengths)} | {min(lengths)} | "
                f"{median_length} | {max(lengths)} |"
            )
        else:
            length_summary.append(f"| {TASK_TITLES[task]} | 0 | — | — | — |")

    return "\n".join(
        [
            "# ShopTune Data Card",
            "",
            "## Dataset summary",
            "",
            f"- Processed examples: **{stats.total_examples}**.",
            (
                f"- Task C: **{task_c_total}** examples, "
                f"**{task_c_unanswerable_ratio:.1%}** unanswerable."
            ),
            "- Inputs are measured as serialized input-field character counts.",
            "- Counts and distributions below cover the processed train, validation, and test "
            "files.",
            "- Licenses are copied from source manifests; they are not a grant of rights for this "
            "combined dataset.",
            "",
            "## Counts per task and split",
            "",
            "| Task | Train | Validation | Test | Total |",
            "|---|---:|---:|---:|---:|",
            *task_rows,
            "",
            chart_links[0],
            "",
            "## Task B label distribution",
            "",
            "| Relevance label | Count | Share of Task B |",
            "|---|---:|---:|",
            *label_rows,
            "",
            chart_links[1],
            "",
            "## Input length histograms",
            "",
            "| Task | Examples | Minimum characters | Median characters | Maximum characters |",
            "|---|---:|---:|---:|---:|",
            *length_summary,
            "",
            chart_links[2],
            "",
            "## Task A attribute coverage",
            "",
            f"Coverage denominator: {stats.task_a_total} Task A examples. `extra` counts as "
            "present when its dictionary is non-empty.",
            "",
            "| Attribute | Non-null/present examples | Coverage |",
            "|---|---:|---:|",
            *attribute_rows,
            "",
            chart_links[3],
            "",
            "## Sources and licenses",
            "",
            "| Source | License in SOURCE.json | URL | Manifest |",
            "|---|---|---|---|",
            *source_rows,
            "",
            "Review the original dataset terms and any source/subset-specific restrictions "
            "before redistribution or deployment.",
            "",
            "## Known biases and limitations",
            "",
            "- **Category imbalance:** The sample reflects selected source configurations, "
            "including All_Beauty metadata, and may not represent the broader product taxonomy. "
            "**TODO: inspect category counts and document underrepresented categories.**",
            "- **English-only coverage:** The current sample appears English-language; "
            "multilingual "
            "coverage and performance are not established. "
            "**TODO: verify language coverage and add multilingual evaluation if needed.**",
            "- **Marketplace-specific wording:** Product titles, queries, and relevance labels "
            "reflect the vocabulary and conventions of the source marketplaces. "
            "**TODO: review transferability to the intended marketplace and add representative "
            "local data.**",
            "",
        ]
    )


def generate_data_card(
    processed_dir: Path,
    raw_dir: Path,
    report_dir: Path,
    root_card_path: Path,
) -> DatasetStats:
    """Generate the report card, charts, and root-level copy.

    Args:
        processed_dir: Directory containing processed split JSONL files.
        raw_dir: Directory containing SOURCE.json manifests.
        report_dir: Destination for data_card.md and PNG charts.
        root_card_path: Destination for the repository-root DATA_CARD.md.

    Returns:
        The statistics used to build the card.

    Raises:
        FileNotFoundError: If required input files or source manifests are missing.
        ValueError: If input rows or task outputs are invalid.
        OSError: If reports cannot be written.

    Example:
        >>> generate_data_card(processed, raw, reports, Path("DATA_CARD.md"))
    """
    stats = collect_dataset_stats(processed_dir, raw_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_charts(stats, report_dir)

    report_card = _render_data_card(stats, chart_prefix="")
    (report_dir / "data_card.md").write_text(report_card, encoding="utf-8")
    root_card_path.parent.mkdir(parents=True, exist_ok=True)
    root_card = _render_data_card(stats, chart_prefix="data/reports/")
    root_card_path.write_text(root_card, encoding="utf-8")

    LOGGER.info(
        "data_card_generated",
        total_examples=stats.total_examples,
        sources=len(stats.sources),
        report_path=str(report_dir / "data_card.md"),
        root_card_path=str(root_card_path),
    )
    return stats


app = typer.Typer(no_args_is_help=True)


@app.command()
def stats() -> None:
    """Generate the configured data card and summary charts.

    Args:
        None.

    Returns:
        None.

    Raises:
        FileNotFoundError: If required split files or source manifests are missing.
        ValueError: If the input data contains invalid task outputs.
        OSError: If report files cannot be written.

    Example:
        ``python -m shoptune.data.stats``
    """
    config = load_config()
    repository_root = Path(__file__).resolve().parents[3]
    generate_data_card(
        processed_dir=Path(config.data.processed_dir),
        raw_dir=Path(config.data.raw_dir),
        report_dir=Path(config.data.reports_dir),
        root_card_path=repository_root / "DATA_CARD.md",
    )


if __name__ == "__main__":
    app()

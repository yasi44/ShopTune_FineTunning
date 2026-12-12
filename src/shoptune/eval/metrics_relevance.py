"""Classification and ranking metrics for search relevance predictions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

LABELS = ("exact", "substitute", "complement", "irrelevant")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}

# NDCG gains are exact=3, substitute=2, complement=1, and irrelevant=0.
# These linear gains keep each relevance tier one point apart.
LABEL_GAINS = {"exact": 3, "substitute": 2, "complement": 1, "irrelevant": 0}


@dataclass(frozen=True)
class RelevanceMetrics:
    """Classification and ranking scores for Task B."""

    accuracy: float
    macro_f1: float
    confusion_matrix: tuple[tuple[int, ...], ...]
    ndcg_at_10: float


def _validate_labels(labels: Sequence[str], field_name: str) -> None:
    for index, label in enumerate(labels):
        if label not in LABEL_TO_INDEX:
            raise ValueError(f"{field_name}[{index}] has unsupported relevance label {label!r}")


def _dcg(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))


def _mean_ndcg_at_10(
    gold_labels: Sequence[str],
    predicted_labels: Sequence[str],
    query_ids: Sequence[str],
) -> float:
    indices_by_query: dict[str, list[int]] = {}
    for index, query_id in enumerate(query_ids):
        indices_by_query.setdefault(query_id, []).append(index)

    query_scores: list[float] = []
    for indices in indices_by_query.values():
        predicted_order = sorted(
            indices,
            key=lambda index: (-LABEL_GAINS[predicted_labels[index]], index),
        )
        ranked_gains = [LABEL_GAINS[gold_labels[index]] for index in predicted_order[:10]]
        ideal_gains = sorted(
            (LABEL_GAINS[gold_labels[index]] for index in indices),
            reverse=True,
        )[:10]
        ideal_dcg = _dcg(ideal_gains)
        query_scores.append(_dcg(ranked_gains) / ideal_dcg if ideal_dcg else 0.0)
    return sum(query_scores) / len(query_scores)


def _save_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(7, 6))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(LABELS)))
    axis.set_xticklabels(LABELS, rotation=35, ha="right")
    axis.set_yticks(range(len(LABELS)))
    axis.set_yticklabels(LABELS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Gold label")
    axis.set_title("Search relevance confusion matrix")

    threshold = max(max(row) for row in matrix) / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)


def compute_relevance_metrics(
    gold_labels: Sequence[str],
    predicted_labels: Sequence[str],
    query_ids: Sequence[str],
    *,
    confusion_matrix_path: str | Path | None = Path("reports/confusion_matrix_relevance.png"),
) -> RelevanceMetrics:
    """Compute classification scores and mean per-query NDCG@10.

    Products tied on a predicted label retain their input order. NDCG is the
    mean across queries; a query with no relevant gold products has NDCG zero.
    The confusion matrix uses gold labels as rows and predictions as columns.
    """
    count = len(gold_labels)
    if count == 0:
        raise ValueError("Relevance metrics require at least one example")
    if len(predicted_labels) != count or len(query_ids) != count:
        raise ValueError("Gold labels, predictions, and query IDs must have equal lengths")

    _validate_labels(gold_labels, "gold_labels")
    _validate_labels(predicted_labels, "predicted_labels")
    for index, query_id in enumerate(query_ids):
        if not query_id:
            raise ValueError(f"query_ids[{index}] must be non-empty")

    matrix = [[0 for _ in LABELS] for _ in LABELS]
    correct = 0
    for gold, predicted in zip(gold_labels, predicted_labels, strict=True):
        matrix[LABEL_TO_INDEX[gold]][LABEL_TO_INDEX[predicted]] += 1
        correct += gold == predicted

    per_label_f1: list[float] = []
    for label_index in range(len(LABELS)):
        true_positives = matrix[label_index][label_index]
        false_positives = sum(row[label_index] for row in matrix) - true_positives
        false_negatives = sum(matrix[label_index]) - true_positives
        denominator = 2 * true_positives + false_positives + false_negatives
        per_label_f1.append(2 * true_positives / denominator if denominator else 0.0)

    confusion_matrix = tuple(tuple(row) for row in matrix)
    if confusion_matrix_path is not None:
        _save_confusion_matrix(matrix, Path(confusion_matrix_path))
    return RelevanceMetrics(
        accuracy=correct / count,
        macro_f1=sum(per_label_f1) / len(LABELS),
        confusion_matrix=confusion_matrix,
        ndcg_at_10=_mean_ndcg_at_10(gold_labels, predicted_labels, query_ids),
    )

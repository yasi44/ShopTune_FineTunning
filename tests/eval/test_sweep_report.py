"""Tests for building a report from sweep CSV and bootstrap evaluation output."""

import csv
import json

from shoptune.eval.sweep_report import generate_report


def test_generate_report_ranks_trials_and_writes_plots_and_takeaways(tmp_path) -> None:
    """Fake sweep results render a ranked report with uncertainty annotations."""
    sweep_dir = tmp_path / "sweep"
    evaluations_dir = sweep_dir / "evaluations"
    sweep_dir.mkdir()
    csv_path = sweep_dir / "trials.csv"
    rows = [
        {
            "trial": 0,
            "rank": 8,
            "learning_rate": 0.0001,
            "task_mix": "equal",
            "val_attribute_extraction_exact_match_rate": 0.60,
            "val_search_relevance_macro_f1": 0.70,
            "val_grounded_qa_faithfulness": 0.80,
            "combined_score": 0.70,
        },
        {
            "trial": 1,
            "rank": 64,
            "learning_rate": 0.0002,
            "task_mix": "weighted",
            "val_attribute_extraction_exact_match_rate": 0.61,
            "val_search_relevance_macro_f1": 0.71,
            "val_grounded_qa_faithfulness": 0.81,
            "combined_score": 0.71,
        },
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        trial_dir = evaluations_dir / f"trial_{row['trial']:02d}"
        trial_dir.mkdir(parents=True)
        payload = {
            "tasks": {
                "attribute_extraction": {
                    "exact_match_rate": {
                        "value": row["val_attribute_extraction_exact_match_rate"],
                        "ci_95": [0.55, 0.75],
                    },
                },
                "search_relevance": {
                    "classification_on_valid_predictions": {
                        "macro_f1": {
                            "value": row["val_search_relevance_macro_f1"],
                            "ci_95": [0.65, 0.80],
                        },
                    },
                },
                "grounded_qa": {
                    "faithfulness": {
                        "value": row["val_grounded_qa_faithfulness"],
                        "ci_95": [0.70, 0.90],
                    },
                },
            },
        }
        (trial_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    output_path = generate_report(csv_path, sweep_dir / "summary.md")
    report = output_path.read_text(encoding="utf-8")

    assert report.index("| 1 | 1 | 64 |") < report.index("| 2 | 0 | 8 |")
    assert "not significant (95% bootstrap intervals overlap)" in report
    assert "Grounded QA faithfulness: 0.810" in report
    assert report.split("## Takeaways\n", maxsplit=1)[1].count("\n- ") == 3
    assert (sweep_dir / "score_vs_rank.png").is_file()
    assert (sweep_dir / "score_vs_learning_rate.png").is_file()

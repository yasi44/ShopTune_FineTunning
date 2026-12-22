# ShopTune Data Card

## Dataset summary

- Processed examples: **956**.
- Task C: **0** examples, **0.0%** unanswerable.
- Inputs are measured as serialized input-field character counts.
- Counts and distributions below cover the processed train, validation, and test files.
- Licenses are copied from source manifests; they are not a grant of rights for this combined dataset.

## Counts per task and split

| Task | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Task A — Attribute extraction | 357 | 71 | 71 | 499 |
| Task B — Search relevance | 327 | 65 | 65 | 457 |
| Task C — Grounded QA | 0 | 0 | 0 | 0 |
| Total | 684 | 136 | 136 | 956 |

![Example counts by task and split](data/reports/task_split_counts.png)

## Task B label distribution

| Relevance label | Count | Share of Task B |
|---|---:|---:|
| exact | 275 | 60.2% |
| substitute | 81 | 17.7% |
| complement | 6 | 1.3% |
| irrelevant | 95 | 20.8% |

![Task B label distribution](data/reports/task_b_label_distribution.png)

## Input length histograms

| Task | Examples | Minimum characters | Median characters | Maximum characters |
|---|---:|---:|---:|---:|
| Task A — Attribute extraction | 499 | 198 | 878 | 5096 |
| Task B — Search relevance | 457 | 64 | 926 | 2642 |
| Task C — Grounded QA | 0 | — | — | — |

![Input length histograms by task](data/reports/input_length_histograms.png)

## Synthetic Task C generation and filtering

Task C teacher examples are generated from catalog fact blocks using the
configured OpenAI-compatible teacher. Responses are cached in
`data/cache/teacher`. The filtering pipeline applies schema/length validation,
fact-citation validation, optional NLI grounding, near-duplicate question
removal, and frozen-test leakage checks. Its machine-readable report is
`data/reports/synthetic_filter_report.json`.

| Filter stage | Rejected | Recorded rejection rate |
|---|---:|---:|
| Schema and length | 0 | 0.0% |
| Fact citations | 0 | 0.0% |
| NLI grounding | 0 | 0.0% |
| Near-duplicate question | 0 | 0.0% |
| Test-split leakage | 0 | 0.0% |
| **Input rows / output rows** | **0 / 0** | **No acceptance rate (empty input)** |

These zero rejection counts do not show that generated examples passed: the
report has no input examples. Task C remains empty in the processed dataset, and
the synthetic-data portion of Phase 5 has not passed its done-check.

## Hyperparameter sweep status

The code defines a 12-combination Optuna grid and writes trial results to
`reports/sweep/trials.csv`, with a ranked Markdown summary generated separately.
Those generated artifacts are absent from the current workspace, so no sweep
scores or best configuration are reported on this card yet.

## Task A attribute coverage

Coverage denominator: 499 Task A examples. `extra` counts as present when its dictionary is non-empty.

| Attribute | Non-null/present examples | Coverage |
|---|---:|---:|
| brand | 0 | 0.0% |
| color | 0 | 0.0% |
| material | 11 | 2.2% |
| size | 3 | 0.6% |
| category | 0 | 0.0% |
| extra | 399 | 80.0% |

![Task A attribute coverage](data/reports/task_a_attribute_coverage.png)

## Sources and licenses

| Source | License in SOURCE.json | URL | Manifest |
|---|---|---|---|
| amazon_reviews_2023:All_Beauty | Not specified by the dataset card | https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023 | amazon_reviews_2023/All_Beauty/SOURCE.json |
| ecinstruct | CC-BY-4.0 dataset card; source/subset licensing may differ and requires verification | https://huggingface.co/datasets/NingLab/ECInstruct | ecinstruct/SOURCE.json |
| esci | Apache-2.0 | https://github.com/amazon-science/esci-data | esci/SOURCE.json |

Review the original dataset terms and any source/subset-specific restrictions before redistribution or deployment.

## Known biases and limitations

- **Category imbalance:** The sample reflects selected source configurations, including All_Beauty metadata, and may not represent the broader product taxonomy. **Planned review: inspect category counts and document underrepresented categories.**
- **English-only coverage:** The current sample appears English-language; multilingual coverage and performance are not established. **Planned review: verify language coverage and add multilingual evaluation if needed.**
- **Marketplace-specific wording:** Product titles, queries, and relevance labels reflect the vocabulary and conventions of the source marketplaces. **Planned review: review transferability to the intended marketplace and add representative local data.**

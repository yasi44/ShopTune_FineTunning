# ShopTune numbers

This file is the shared source of measured project numbers for reports and documentation. Values are taken from the artifacts named in the source column. `Not recorded` means no usable measurement was found; configuration defaults and empty runs are not treated as measured results.

## Model and training

| Fact | Recorded value | Source |
|---|---|---|
| Final model name | Not recorded (no completed trained model is recorded) | `reports/results.md` notes no completed SFT row; local MLflow artifacts under `mlruns/` |
| Base model evaluated | `Qwen/Qwen2.5-0.5B-Instruct` (smoke mode) | `reports/runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json` |
| Adapter size | Not recorded (no valid trained adapter; local `adapter_model.safetensors` placeholders are 12 bytes) | `mlruns/1/*/artifacts/adapter/adapter_model.safetensors` |
| LoRA rank / alpha | Not recorded as final-run values. MLflow logged smoke configuration `r=16`, `alpha=32`. | `mlruns/474948360009236625/*/params/train.lora.r`; `.../params/train.lora.alpha` |
| SFT learning rate | Not recorded as a confirmed completed-run value. MLflow smoke configuration: `0.0002`. | `mlruns/474948360009236625/*/params/train.learning_rate` |
| DPO learning rate | Not recorded as a confirmed completed-run value. MLflow smoke configuration: `0.000001`. | `mlruns/474948360009236625/*/params/train.dpo.learning_rate` |
| Quantization used for training | MLflow smoke configuration: `none`; final model quantization Not recorded. | `mlruns/474948360009236625/*/params/train.quantization` |

The MLflow entries above are configuration logs, mostly smoke runs, and do not establish that a full training run completed or produced a release model.

## Dataset sizes and synthetic filtering

| Task | Train | Validation | Test | Total | Source |
|---|---:|---:|---:|---:|---|
| Task A — attribute extraction | 357 | 71 | 71 | 499 | `data/reports/data_card.md` |
| Task B — search relevance | 327 | 65 | 65 | 457 | `data/reports/data_card.md` |
| Task C — grounded QA | 0 | 0 | 0 | 0 | `data/reports/data_card.md` |
| All tasks | 684 | 136 | 136 | 956 | `data/reports/data_card.md` |

| Synthetic rejection fact | Recorded value | Source |
|---|---:|---|
| Synthetic filter input/output rows | Not recorded (report records 0 / 0, so no rejection-rate estimate is supported) | `data/reports/synthetic_filter_report.json` |
| Schema and length rejection rate | Not recorded | `data/reports/synthetic_filter_report.json` |
| Fact citation rejection rate | Not recorded | `data/reports/synthetic_filter_report.json` |
| Grounding NLI rejection rate | Not recorded | `data/reports/synthetic_filter_report.json` |
| Near-duplicate question rejection rate | Not recorded | `data/reports/synthetic_filter_report.json` |
| Test split leakage rejection rate | Not recorded | `data/reports/synthetic_filter_report.json` |
| Dataset duplicate removal (not synthetic filtering) | 44 of 1,000 rows: 3 exact and 41 near duplicates | `data/reports/dedup_report.json` |

## Evaluation metrics

Only the zero-shot smoke evaluation is currently in the saved results. Percentages below include the reported 95% confidence interval. `Not recorded` means there is no corresponding saved measurement. Task C has no labeled examples in this dataset.

| Method | Task A JSON validity | Task A schema validity | Task A exact match | Task A hallucinated values | Task B accuracy (incl. invalid) | Task B valid-prediction macro-F1 | Task B NDCG@10 | Task C |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-shot | 83.1% (73.2–91.5%) | 70.4% (59.1–80.3%) | 0.0% (0.0–0.0%) | 25.6% (19.4–32.3%) | 1.5% (0.0–4.6%) | 4.5% (0.0–7.9%) | 69.4% (38.8–100.0%) | Not recorded; 0 labeled rows |
| Few-shot | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Classical | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| SFT | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| DPO | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

Source for all measured zero-shot cells: `reports/runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json`; formatted summary: `reports/results.md`.

| Additional comparison | Recorded value | Source |
|---|---|---|
| DPO hallucination change | Not recorded (no DPO evaluation) | `reports/results.md`; `reports/runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json` |
| Forgetting-benchmark delta | Not recorded (no recorded benchmark comparison found) | `reports/` |

## Quantization comparison

| Variant | Model size | Quality loss | Tokens/sec | Source |
|---|---:|---:|---:|---|
| bf16 | Not recorded | Not recorded | Not recorded | `reports/` |
| AWQ | Not recorded | Not recorded | Not recorded | `reports/` |
| GGUF | Not recorded | Not recorded | Not recorded | `reports/` |

## Load test and training cost

| Fact | Recorded value | Source |
|---|---|---|
| Load test hardware label | Not recorded | `reports/load/` (no load results found) |
| p95 latency at 1 user | Not recorded | `reports/load/` |
| p95 latency at 8 users | Not recorded | `reports/load/` |
| p95 latency at 32 users | Not recorded | `reports/load/` |
| Training time per full run | Not recorded (available MLflow runs are smoke/configuration runs, not a documented full run) | `mlruns/` |
| Approximate GPU cost per full run | Not recorded (no full-run duration, hardware price, or cost record) | `mlruns/`; `reports/runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json` |

The zero-shot smoke evaluation's measured token rate is 6.82 tokens/sec (95% CI: 6.43–7.20), and its p95 latency is 10.79 seconds (95% CI: 9.79–12.79). These are single-run evaluation measurements, not load-test results. Source: `reports/runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json`.

## Why one source of truth

Every document should reuse these values so that model cards, results pages, and project summaries report the same numbers and confidence intervals. When a measurement changes, update this file from its underlying artifact first, then update any derived documents. This also keeps Not recorded evidence visible instead of letting different documents fill gaps with inconsistent guesses.

# Results

## Summary

- The only saved evaluation is a zero-shot smoke run of `Qwen/Qwen2.5-0.5B-Instruct` on the test split; no completed fine-tuned model result is recorded.
- Task A JSON validity was **83.1%** (95% CI: **73.2–91.5%**), while exact match was **0.0%** (95% CI: **0.0–0.0%**).
- Task B accuracy including invalid outputs was **1.5%** (95% CI: **0.0–4.6%**); macro-F1 on valid predictions was **4.5%** (95% CI: **0.0–7.9%**).
- Task C has no labeled test examples, so no grounded QA result is available.
- Fine-tuning gains, sweep choices, quantization trade-offs, and load-test behavior cannot be established from the saved evidence.

## Setup

The recorded run used the smoke-mode base model `Qwen/Qwen2.5-0.5B-Instruct`, evaluated on the test split. The metrics artifact records **136** total examples: **71** for attribute extraction and **65** for search relevance; there were no Task C examples. The run config used greedy generation and bootstrap confidence intervals; values below retain the reported 95% confidence intervals. The source artifacts are [`metrics.json`](runs/Qwen_Qwen2.5-0.5B-Instruct/metrics.json) and [`predictions.jsonl`](runs/Qwen_Qwen2.5-0.5B-Instruct/predictions.jsonl).

## Main comparison

Every available method and task is shown below. `Not recorded` means the workspace has no saved result for that cell; it does not mean zero performance. Task C results are unavailable because the test data contains no labeled examples.

| Method / model | Task A JSON validity | Task A schema validity | Task A exact match | Task A hallucinated values | Task B schema validity | Task B accuracy (incl. invalid) | Task B valid accuracy | Task B valid macro-F1 | Task B NDCG@10 | Task C faithfulness / refusal metrics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-shot — `Qwen/Qwen2.5-0.5B-Instruct` | 83.1% (73.2–91.5%) | 70.4% (59.1–80.3%) | 0.0% (0.0–0.0%) | 25.6% (19.4–32.3%) | 15.4% (7.7–24.6%) | 1.5% (0.0–4.6%) | 10.0% (0.0–18.8%) | 4.5% (0.0–7.9%) | 69.4% (38.8–100.0%) | Not recorded; no labeled examples |
| Few-shot | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Classical | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| SFT | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| DPO | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

Source for all measured cells: [`docs/NUMBERS.md`](../docs/NUMBERS.md).

### Task A — attribute extraction

![Task A metrics](charts/task_a_metrics.png)

### Task B — search relevance

![Task B metrics](charts/task_b_metrics.png)

### Task C — grounded QA

![Task C metrics](charts/task_c_metrics.png)

The Task C chart has no measured scores because the saved evaluation contains no labeled Task C rows.

## What fine-tuning improved and by how much

**Not recorded.** There is no completed SFT evaluation to compare with the zero-shot baseline. Without a candidate score and its uncertainty, no improvement amount can be calculated. No cross-model or cross-method difference can be tested against confidence intervals; any claim that fine-tuning helped would exceed the available evidence.

## SFT vs DPO

**Not recorded.** The saved reports do not contain completed SFT or DPO evaluation results. DPO hallucination change and the forgetting-benchmark delta are also Not recorded in [`docs/NUMBERS.md`](../docs/NUMBERS.md). There is no basis here to say DPO improved quality, preserved general capability, or outperformed SFT.

## Hyperparameter sweep findings

**Not recorded.** Sweep trial results and a ranked summary are absent from the workspace. The report cannot identify a best rank, alpha, learning rate, or task mix from measurements. MLflow contains smoke configuration entries, but those are not sweep outcomes or confirmed full-run hyperparameters.

## Quantization trade-offs

| Variant | Model size | Quality loss | Tokens/sec |
|---|---:|---:|---:|
| bf16 | Not recorded | Not recorded | Not recorded |
| AWQ | Not recorded | Not recorded | Not recorded |
| GGUF | Not recorded | Not recorded | Not recorded |

No measured quantization comparison is available, so there is no evidence here to quantify a quality/performance trade-off or recommend a variant. Source: [`docs/NUMBERS.md`](../docs/NUMBERS.md).

## Serving performance

The zero-shot evaluation run recorded p50 latency of **4.87 seconds** (95% CI: **4.56–5.23 seconds**), p95 latency of **10.79 seconds** (95% CI: **9.79–12.79 seconds**), and mean throughput of **6.82 tokens/second** (95% CI: **6.43–7.20**). These are single evaluation-run measurements, not a concurrency/load-test summary. Load-test hardware and p95 latency at **1**, **8**, and **32** users are Not recorded, so concurrency scaling is unknown. Source: [`docs/NUMBERS.md`](../docs/NUMBERS.md).

## Error analysis

Examples below are qualitative comparisons with the saved reference labels. Some reference labels appear sparse, so disagreement with a label alone does not establish that the model output is factually false. Task C has no prediction rows and cannot support representative examples.

### Task A — attribute extraction

| Failure category | Representative example |
|---|---|
| Invalid JSON output | For a footwear product, the prediction ended inside an unterminated JSON string and could not be parsed. |
| Predicted value disagrees with a null reference field | For a boot listing, the prediction supplied `brand: Lucchese` while the reference brand field was null. The product input itself includes the brand, so this may reflect an incomplete reference label. |
| Wrong field or value relative to the reference | For a glove listing, the reference records the product type under `extra.type`; the prediction instead puts a material description in `size` and emits other unsupported fields. |

### Task B — search relevance

| Failure category | Representative example |
|---|---|
| Invalid response schema from an overlong reason | For an item whose reference label is `exact`, the model response failed validation because its reason exceeded the schema word limit. |
| Relevance label mismatch | For an item whose reference label is `exact`, the prediction is `complement`. |
| Repeated `complement` prediction across distinct relevance classes | For an item whose reference label is `irrelevant`, the prediction is `complement`; the saved valid predictions also show `complement` for exact and substitute references. |

### Task C — grounded QA

| Failure category | Representative example |
|---|---|
| Unsupported answer | Not recorded; there are no labeled Task C examples or predictions. |
| Missed refusal | Not recorded; there are no labeled Task C examples or predictions. |
| Incorrect citation or grounding | Not recorded; there are no labeled Task C examples or predictions. |

## Honest negative results

- No completed trained adapter or confirmed final model is available, so this report does not claim SFT or DPO gains.
- Task C generation/filtering has no input examples, and Task C evaluation has no labeled examples; grounded QA is unmeasured.
- Few-shot and classical results are absent, so they cannot be compared with the zero-shot run.
- Sweep results are absent, so no best hyperparameter setting is established.
- Quantization sizes, quality changes, and speed results are absent; no quantization recommendation is supported.
- Load-test results are absent, so behavior as concurrency grows is unknown.
- Task A exact match is **0.0%** (95% CI: **0.0–0.0%**) in the saved zero-shot run; Task B accuracy including invalid predictions is **1.5%** (95% CI: **0.0–4.6%**). These are weak measured outcomes, not evidence of a successful model.
- For each Not recorded model comparison, the difference is not estimable. The available intervals cannot be used to claim that any unmeasured change is larger or smaller than its uncertainty.

## How to write results that hold up under questioning

For every claim, name the model, split, task, metric, and source artifact. Show the confidence interval beside the estimate, state the sample and evaluation limitations, and distinguish a measured result from a configuration setting. For comparisons, report the measured difference with its uncertainty and avoid claiming an improvement when the evidence is Not recorded or the difference is smaller than the uncertainty. Keep failed runs and empty tasks visible so readers can tell what the experiment did not establish.

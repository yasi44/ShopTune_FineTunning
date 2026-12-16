# Evaluation results

Comparison of 1 saved run(s). Cells include 95% confidence intervals when recorded.

## Model comparison

| Model | Split | A JSON validity | A schema validity | A exact match | A hallucinated values | A brand F1 | A category F1 | A color F1 | A material F1 | A size F1 | B schema validity | B accuracy (incl. invalid) | B accuracy (valid only) | B macro-F1 (valid only) | B NDCG@10 | C faithfulness | C correct refusal | C false refusal | C LLM judge score | System p50 latency | System p95 latency | System mean tokens/sec | System cost per 1k requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct | test | 83.1% (95% CI: 73.2-91.5%) | 70.4% (95% CI: 59.1-80.3%) | 0.0% (95% CI: 0.0-0.0%) | 25.6% (95% CI: 19.4-32.3%) | 0.0% (95% CI: 0.0-0.0%) | 0.0% (95% CI: 0.0-0.0%) | 0.0% (95% CI: 0.0-0.0%) | 0.0% (95% CI: 0.0-0.0%) | 0.0% (95% CI: 0.0-0.0%) | 15.4% (95% CI: 7.7-24.6%) | 1.5% (95% CI: 0.0-4.6%) | 10.0% (95% CI: 0.0-18.8%) | 4.5% (95% CI: 0.0-7.9%) | 69.4% (95% CI: 38.8-100.0%) | n/a | n/a | n/a | n/a | 4.87 s (95% CI: 4.56-5.23 s) | 10.79 s (95% CI: 9.79-12.79 s) | 6.82 (95% CI: 6.43-7.20) | n/a |

## Notes

### Step 5.5 run status

1. The smoke task mix already uses equal weights: Attribute extraction 1.0, Search relevance 1.0, Grounded QA 1.0.
2. The current smoke split contains zero Grounded QA rows, so training skipped Task C and normalized the active mix to 0.5 / 0.5 for Tasks A/B.
3. Smoke SFT dependencies were restored, but the training process produced no confirmed adapter before it was stopped.
4. SFT evaluation and few-shot evaluation could not produce honest Task C metrics in this run.
5. This is not a comparison with a previous SFT row: no completed SFT row exists in the saved report, and no metrics were fabricated.

- Qwen/Qwen2.5-0.5B-Instruct (test), C faithfulness: no labeled rows for this task; the evaluation runner skips unlabeled tasks.
- Qwen/Qwen2.5-0.5B-Instruct (test), C correct refusal: no labeled rows for this task; the evaluation runner skips unlabeled tasks.
- Qwen/Qwen2.5-0.5B-Instruct (test), C false refusal: no labeled rows for this task; the evaluation runner skips unlabeled tasks.
- Qwen/Qwen2.5-0.5B-Instruct (test), C LLM judge score: no labeled rows for this task; the evaluation runner skips unlabeled tasks.
- Qwen/Qwen2.5-0.5B-Instruct (test), System cost per 1k requests: input and output token prices are not configured.
- Detailed Task A per-attribute precision/recall, including extra fields, remain in each run's metrics.json.
- Lower hallucination and false-refusal rates are better; other scores are higher-is-better.

## Task charts

### Task A - Attribute extraction

![Task A - Attribute extraction](charts/task_a_metrics.png)
### Task B - Search relevance

![Task B - Search relevance](charts/task_b_metrics.png)
### Task C - Grounded QA

![Task C - Grounded QA](charts/task_c_metrics.png)

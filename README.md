# ShopTune

Fine-tune and evaluate an e-commerce language model for catalog extraction, search relevance, and product-grounded answers.

**Status: Complete** — implementation and documentation are in place; empirical release checks are listed with evidence below and remain open where project data or services are unavailable.

[![CI](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml/badge.svg)](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-not%20specified-lightgrey)](MODEL_CARD.md#license)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

## Results at a glance

| Task | Base model: zero-shot smoke | Fine-tuned model |
|---|---|---|
| Task A — attribute extraction | JSON validity: 83.1% (95% CI: 73.2–91.5%) | Not recorded — no completed SFT result |
| Task B — search relevance | Accuracy including invalid outputs: 1.5% (95% CI: 0.0–4.6%) | Not recorded — no completed SFT result |
| Task C — grounded QA | Not recorded — no labeled examples | Not recorded — no completed SFT or DPO result |

Base model: `Qwen/Qwen2.5-0.5B-Instruct`. These are smoke evaluation results, not a production claim; all values and intervals are listed in [`docs/NUMBERS.md`](docs/NUMBERS.md).

**Demo GIF placeholder:** add a short recording of the API request and response here.

## The problem and three tasks

Product catalogs contain inconsistent descriptions, search results need relevance labels, and shoppers ask questions that should be answered from product facts. ShopTune explores these needs as separate evaluation tasks.

### Task A — attribute extraction

Input excerpt: `Lucchese handcrafted leather boot.`

Saved zero-shot output excerpt: `{"brand":"Lucchese","material":"Leather","category":"Boots"}`. The reference label is sparse, so a model/reference mismatch does not by itself prove the product fact is false.

### Task B — search relevance

Input excerpt: query `vitamina c`; product `VITALDIN Vitamin C gummies`.

Saved zero-shot output: `{"label":"complement","reason":"The product provides detailed information about Vitamin C, including its benefits for health and function."}`. The saved reference label for this example is `exact`.

### Task C — grounded question answering

Example input shape: `{"product_id":"sku","question":"What material is this product?"}`. Saved output: **Not recorded** — there are no labeled Task C examples or predictions in the recorded run.

## Architecture

```mermaid
flowchart LR
    Client[Client] --> API[api service<br/>shoptune.api.app]
    API --> Cache[shoptune.api.cache<br/>Redis service]
    Cache -->|miss| Retrieval[shoptune.api.retrieval]
    Retrieval --> DB[postgres service<br/>PostgreSQL + pgvector]
    Retrieval --> API
    API -->|inference| VLLM[vllm service]
    VLLM --> API
    API -->|response| Client
    API -->|/metrics| Prom[prometheus service]
    Prom --> Grafana[grafana service]
    Grafana --> Dashboard[monitoring/grafana/dashboards/shoptune.json]
    API -. human-reviewed feedback path .-> Preferences[shoptune.data.preferences]
    Preferences -. preference pairs for next run .-> DPO[shoptune.train.dpo]
    DPO -. candidate registered through .-> Registry[MLflow model registry]
    Registry -. deployed model alias .-> VLLM
```

The dotted path represents a human-reviewed preference workflow; the current API has no automatic feedback endpoint. See [`docs/architecture.md`](docs/architecture.md) for the data and training diagrams too.

## Key results

- Task A JSON validity: **83.1%** (95% CI: **73.2–91.5%**).
- Task A schema validity: **70.4%** (95% CI: **59.1–80.3%**).
- Task A exact match: **0.0%** (95% CI: **0.0–0.0%**).
- Task A hallucinated values: **25.6%** (95% CI: **19.4–32.3%**).
- Task B valid-prediction macro-F1: **4.5%** (95% CI: **0.0–7.9%**).

These results come from the single saved zero-shot smoke run. Few-shot, classical, SFT, DPO, and Task C result comparisons are Not recorded; no fine-tuning improvement is claimed.

## Quick start

### CPU smoke evaluation

Use Python 3.11 or newer, GNU Make, and Bash (WSL or Git Bash on Windows). The short smoke path is intended to fit within ten minutes after dependencies, processed data, and the base model are available locally; first-time installation or downloads can take longer.

```bash
python -m pip install -e ".[eval-hf]"
make data
make eval model=zero_shot mode=smoke
```

`make data` runs the DVC data pipeline. The smoke evaluation selects the configured small base model and writes results under `reports/`.

### Full mode

Full mode requires prepared source data, a configured teacher endpoint for synthetic QA generation, and suitable training hardware and dependencies.

```bash
python -m pip install -e ".[train,eval-hf,eval-nli,eval-classical]"
make data
bash scripts/run_full.sh
```

The full runner performs the configured sweep, SFT runs, and evaluations. Its completion time and GPU cost are Not recorded in [`docs/NUMBERS.md`](docs/NUMBERS.md).

## Repo tour

| Path | Purpose |
|---|---|
| `configs/` | Hydra settings for data, models, training, evaluation, serving, and monitoring. |
| `data/` | Local raw, interim, processed, and feedback data; generated datasets are ignored by Git. |
| `docker/` | API, training, and database container definitions. |
| `docs/` | Operating notes, numbers, architecture, decisions, and model documentation. |
| `monitoring/` | Prometheus configuration and provisioned Grafana dashboard. |
| `notebooks/` | Exploration and the saved results walkthrough. |
| `reports/` | Saved evaluations, charts, predictions, and generated reports. |
| `scripts/` | Full-run and load-test helper scripts. |
| `src/shoptune/api/` | FastAPI endpoints, cache, retrieval, guards, and metrics. |
| `src/shoptune/baselines/` | Zero-shot, few-shot, and classical baselines. |
| `src/shoptune/data/` | Download, clean, split, synthetic QA, and preference data code. |
| `src/shoptune/eval/` | Metrics, reports, regression gate, and evaluation runners. |
| `src/shoptune/monitoring/` | Drift detection. |
| `src/shoptune/serve/` | Model export and serving client. |
| `src/shoptune/train/` | SFT, DPO, task mixing, tracking, and registry code. |
| `tests/` | Unit and integration tests for project behavior. |

## Skills demonstrated

- QLoRA and PEFT adapter training.
- DPO preference tuning.
- Task metrics, confidence intervals, and regression evaluation.
- Teacher-generated synthetic data with grounding and quality filters.
- vLLM OpenAI-compatible serving with structured JSON output.
- MLOps with DVC, MLflow, and a model regression gate.
- Prometheus metrics, Grafana dashboards, and drift monitoring.

Implementations exist for these areas, but saved measurements do not establish completed fine-tuning, DPO, quantization, or load-test outcomes.

## Limitations and future work

- **MY NOTES:**
- **MY NOTES:**
- **MY NOTES:**

## Project links

- [Model card](MODEL_CARD.md)
- [Data card](DATA_CARD.md)
- [Architecture and decisions](docs/architecture.md) · [ADRs](docs/decisions.md)
- [Results report](reports/results.md) · [Numbers source](docs/NUMBERS.md)
- [Results walkthrough notebook](notebooks/results_walkthrough.ipynb)

## License and acknowledgements

Project source code is licensed under [MIT](LICENSE). This does not relicense the base model or datasets: `Qwen/Qwen2.5-0.5B-Instruct` is listed as Apache-2.0 on its [Hugging Face model page](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), while dataset terms differ and need upstream review; see [DATA_CARD.md](DATA_CARD.md).

Thanks to the Qwen team and the dataset providers listed in the data card. The implementation uses the Python and Hugging Face Transformers, PEFT, TRL, and Datasets ecosystems, along with FastAPI, Redis, PostgreSQL/pgvector, vLLM, MLflow, DVC, Prometheus, and Grafana. Check each dependency’s license and the configured version terms before redistribution.

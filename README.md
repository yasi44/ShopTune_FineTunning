# ShopTune

[![CI](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml/badge.svg)](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml)

ShopTune is a production-style project for fine-tuning one small open-weight LLM to perform product attribute extraction, search relevance grading, and grounded e-commerce question answering.

Status: Phase 5 implementation complete; done-check pending generated-data and sweep evidence

## Project structure

```text
.
├── .github/workflows/   GitHub Actions CI for linting, typing, and tests
├── configs/             Hydra defaults and data/model/train/eval/serve/mode groups
├── data/                Local data storage; raw and processed data are git-ignored
├── docker/              Docker assets for later phases
├── monitoring/          Monitoring assets for later phases
├── notebooks/           Exploration and results walkthroughs
├── reports/             Generated experiment reports
├── scripts/             Project helper scripts
├── src/shoptune/        Installable Python package using the src layout
│   ├── api/             API package
│   ├── baselines/       Baseline model package
│   ├── data/            Dataset processing package
│   ├── eval/            Evaluation package
│   ├── serve/           Model serving package
│   ├── train/           Training package
│   └── utils/           Hydra config, logging, seed, and run metadata utilities
├── tests/utils/         Unit tests for project utilities
├── .env.example         Documented environment variable placeholders
├── .gitignore           Excludes local data, secrets, caches, and model artifacts
├── .pre-commit-config.yaml  Code quality and secret-scanning hooks
├── Makefile             Short commands for setup, lint, formatting, and tests
└── pyproject.toml       Package metadata, dependencies, and tool configuration
```

## Quick start

Requires Python 3.11. In PowerShell, create and activate a virtual environment,
then install the project and its development tools:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Inspect the merged smoke configuration and run the Phase 1 quality checks:

```powershell
python -m shoptune.utils.show_config mode=smoke
python -m ruff check src tests
python -m black --check src tests
python -m mypy src
python -m pytest -q
```

With GNU Make installed, the corresponding setup and quality-check command is:

```powershell
make setup lint test
```

## Evaluation

The evaluation runner compares the zero-shot, retrieved few-shot, and classical
baselines on the frozen test split. Each run saves its metrics and predictions
under `reports/runs/`; the `make eval` target refreshes `reports/results.md` and
the Task A/B/C comparison charts under `reports/charts/`.

Install the optional model dependencies used by the baselines:

```powershell
python -m pip install -e ".[eval-hf,eval-nli,eval-classical]"
python -m spacy download en_core_web_sm
```

Run the smoke evaluations and then review the aggregate report:

```powershell
make eval model=zero_shot mode=smoke
make eval model=few_shot mode=smoke
make eval model=classical mode=smoke
```

Few-shot evaluation uses the BGE sentence encoder; the classical baseline
fine-tunes DeBERTa for one epoch on a small training subset in smoke mode.

## Synthetic data

Task C synthetic questions and answers are generated from catalog fact blocks by
the configured OpenAI-compatible teacher (`data.teacher_base_url` and
`data.teacher_model`). Teacher responses are cached under `data/cache/teacher`.
The filter validates schema and length, verifies cited facts, optionally checks
NLI grounding, removes near-duplicate questions, and rejects examples that
overlap the frozen test set. Rejection counts and rates are written to
`data/reports/synthetic_filter_report.json`.

The current recorded filter report has **0 input rows and 0 output rows**. It
shows 0 rejections at each stage, but those rates are vacuous because no rows
were evaluated; synthetic Task C data has not yet been confirmed to pass the
filters. The configured teacher endpoint must generate examples before this
check can pass.

## Sweep results

The Optuna grid implementation searches 12 combinations of LoRA rank, learning
rate, and task mix. Trial scores use validation metrics, and the report command
can rank trials and show score plots:

```bash
python -m shoptune.train.sweep --max-trials 12 mode=smoke eval.nli_enabled=true
python -m shoptune.eval.sweep_report
```

Run these after the synthetic filter and split stages have produced labeled Task
C validation examples; faithfulness scoring requires NLI to be enabled.

There is currently no `reports/sweep/trials.csv` or ranked summary in the
workspace, so no measured sweep result can be reported yet. Phase 5's done-check
requires both non-empty filtered synthetic data with meaningful rejection
statistics and a generated ranked sweep table. Until those artifacts exist,
the phase status remains pending validation.


## Preference tuning

### What is DPO?

Direct Preference Optimization (DPO) is a training method that teaches a model which answers are better using pairs of preferred and rejected responses. In ShopTune, we use DPO to encourage the model to provide grounded product answers instead of inventing unsupported product information. We train DPO on top of our best SFT adapter and compare its performance against SFT.

### Results

| Metric | SFT | DPO | Change |
|---|---:|---:|---:|
| Task A main metric | Pending | Pending | Pending |
| Task B main metric | Pending | Pending | Pending |
| Task C hallucination rate | Pending | Pending | Pending |
| General benchmark | Pending | Pending | Pending |

*Replace pending values with actual evaluation results. Report percentage-point differences and include the evaluation sample sizes.*

### Limitations

- Preference pairs are partly synthetic and may not represent all real customer questions.
- DPO performance depends on the quality of chosen and rejected responses.
- Improvements in faithfulness do not guarantee complete elimination of hallucinations.
- General benchmark results cover only a small sample and cannot establish that all general capabilities are preserved.
- Evaluation metrics and automated judges can contain measurement errors.

### Project status

Phase 6 complete
DPO training, preference evaluation, hallucination analysis, regression checking, and general-capability forgetting evaluation.

## Phase 7.5: model serving

Export the merged model to AWQ or GGUF before starting a server. Set `AWQ_MODEL_PATH`
and `GGUF_MODEL_PATH` to the resulting directories in `.env` (defaults are the
project's `outputs/export/awq` and `outputs/export/gguf`). Start the GPU server
with `docker compose --profile gpu up vllm`; start the CPU GGUF server with
`docker compose --profile cpu up llama-cpp`. Both expose the OpenAI-compatible
API at `http://localhost:8000/v1`. Configure the Python client with
`model.api_base=http://localhost:8000/v1` and the served model name.

The vLLM service mounts the exported AWQ directory at `/model` and runs
`vllm/vllm-openai` with `--max-model-len` (default 2048) and
`--gpu-memory-utilization` (default 0.90); override those with
`VLLM_MAX_MODEL_LEN` and `VLLM_GPU_MEMORY_UTILIZATION`. These are the current
vLLM engine flags. The client sends JSON Schema constraints using the current
`structured_outputs: {json: schema}` API; the older `guided_json` request field
was removed in vLLM 0.12.0. `ShopTuneClient` applies the `ProductAttributes`
schema for Task A and `RelevanceLabel` for Task B, then validates the returned
JSON locally. Task C remains free text.

For multi-LoRA serving, run the vLLM image with `--enable-lora` and
`--lora-modules <served-name>=<unmerged-adapter-path>` (and mount the adapter
directory into the container). Send `<served-name>` as the `model` in chat
completion requests. The base model must match the adapter's recorded base;
the AWQ service above uses the merged AWQ artifact, so configure the LoRA
service against its compatible base model rather than loading an adapter on an
already merged checkpoint.

Continuous batching schedules requests together dynamically: a new request can
join generation while other requests are still producing tokens, instead of
waiting for a fixed batch to finish. It improves GPU use and throughput for
concurrent serving. Guided decoding constrains token choices so the generated
Task A/B response conforms to the requested JSON schema. It does not guarantee
that extracted facts are correct or grounded. We use it for these tasks because
their consumers need predictable keys and label values; Task C benefits from
natural language and therefore uses unconstrained text.

## Phase 7.4: catalog retrieval

Start the pgvector database with `make postgres-up`, then install the retrieval
extras and load Phase 5's `data/interim/catalog_facts.jsonl` using
`pip install -e ".[retrieval]"` and `make load-catalog`. The `get_facts`
function returns matching fact IDs and text for a product, ranked by cosine
similarity. An unknown product returns an empty list.

Copy `.env.example` to `.env` and set a local `POSTGRES_PASSWORD` before starting
Compose. Set `DATABASE_URL` to match those local Postgres credentials before
running the loader. Keep the password in local environment configuration rather
than in source code.

An embedding is a list of 384 numbers that represents a sentence's meaning in a
space where texts with similar meaning tend to have nearby vectors. At query
time, pgvector compares a question vector with stored fact vectors using cosine
distance. Its HNSW index builds a navigable graph connecting nearby vectors;
search follows promising graph links to find close matches without comparing
the question against every fact. This is approximate nearest-neighbour search:
it is fast at catalog scale and can trade a small amount of recall for speed.

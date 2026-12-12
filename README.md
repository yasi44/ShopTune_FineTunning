# ShopTune

[![CI](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml/badge.svg)](https://github.com/yasi44/ShopTune_FineTunning/actions/workflows/ci.yml)

ShopTune is a production-style project for fine-tuning one small open-weight LLM to perform product attribute extraction, search relevance grading, and grounded e-commerce question answering.

Status: Phase 3 complete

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

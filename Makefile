.DEFAULT_GOAL := help

.PHONY: help setup lint format test clean data mlflow-up train-sft train-dpo eval compare regression-check forgetting export serve load-test load-catalog postgres-up

# model: Evaluation target such as zero_shot, few_shot, or sft.
model ?= zero_shot

# adapter: Local PEFT adapter directory used by `make eval model=sft`.
adapter ?=

# mode: Hydra resource mode used by evaluation; smoke is the safe default.
mode ?= smoke

# export_adapter: Local adapter path or MLflow registry name (optionally name@version).
export_adapter ?= shoptune-dpo

# export_output: Merged-model destination; change it to preserve multiple adapters.
export_output ?= outputs/export/merged

# train_overrides: Optional Hydra overrides appended to the SFT command.
train_overrides ?=

# dpo_overrides: Optional Hydra overrides appended to the DPO command.
dpo_overrides ?=

# a and b: Evaluation model aliases used by paired bootstrap comparison.
a ?= sft
b ?= dpo

# help: List every available Make target and its description.
help:
	@python -c "print('Usage: make <target>\n\nTargets:\n  help         List all targets\n  setup        Install the project with development dependencies\n  lint         Run Ruff, Black checks, and mypy\n  format       Format Python code with Ruff and Black\n  test         Run the pytest test suite\n  clean        Remove caches and generated Python/build files\n  data         Reproduce the configured data pipeline with DVC\n  mlflow-up    Start the local MLflow tracking server\n  	train-sft    Run supervised fine-tuning (mode=smoke or full)\n  train-dpo    Train DPO from the configured SFT adapter\n  		eval         Run a baseline or SFT adapter evaluation and refresh reports\n  export       Merge a LoRA adapter into a standalone bf16 model\n  serve        Not implemented yet (Phase 7)\n  load-test    Not implemented yet (Phase 8)')"

# setup: Install the package in editable mode with development dependencies.
setup:
	python -m pip install -e ".[dev]"

# lint: Check source formatting and static types.
lint:
	ruff check src tests
	black --check src tests
	mypy src

# format: Apply the project's Python formatters.
format:
	ruff format src tests
	black src tests

# test: Run all tests and report failures.
test:
	pytest -q

# clean: Remove caches and generated Python/build files.
clean:
	python -c "import shutil; [shutil.rmtree(path, ignore_errors=True) for path in ('build', 'dist', '.pytest_cache', '.mypy_cache', '.ruff_cache', 'htmlcov', '.coverage', '__pycache__')]"

# data: Reproduce the configured data pipeline with DVC.
data:
	dvc repro

# mlflow-up: Start the local MLflow tracking server on port 5000.
mlflow-up:
	docker compose up -d mlflow

# postgres-up: Start Postgres with pgvector for catalog retrieval.
postgres-up:
	docker compose up -d postgres

# load-catalog: Embed Phase 5 fact blocks and load them into Postgres.
load-catalog:
	python -m shoptune.api.retrieval

# train-sft: Run supervised fine-tuning with the selected Hydra mode.
train-sft:
	python -m shoptune.train.sft mode=$(mode) $(train_overrides)

# train-dpo: Run DPO fine-tuning from the configured SFT adapter.
train-dpo:
	python -m shoptune.train.dpo mode=$(mode) $(dpo_overrides)

# eval: Run a baseline and refresh reports/results.md plus task comparison charts.
eval:
ifeq ($(model),sft)
	python -m shoptune.eval.run model=sft adapter="$(adapter)" mode=$(mode)
else ifeq ($(model),dpo)
	python -m shoptune.eval.run model=dpo adapter="$(adapter)" mode=$(mode)
else
	python -m shoptune.baselines.$(model) mode=$(mode)
endif
	python -m shoptune.eval.report

# compare: Compare two saved evaluation runs with paired bootstrap intervals.
compare:
	python -m shoptune.eval.compare --a $(a) --b $(b)

# regression-check: Fail on a DPO regression beyond the configured Task A/B threshold.
regression-check:
	python -m shoptune.eval.compare --regression-check --a sft --b dpo

# forgetting: Run a small general benchmark on the base, SFT, and DPO models.
forgetting:
	python -m shoptune.eval.forgetting --mode $(mode)

# export: Merge the selected adapter into a standalone bf16 serving model.
export:
	python -m shoptune.serve.export merge --adapter "$(export_adapter)" --mode $(mode) --output "$(export_output)"

# serve: Reserved for the vLLM and API serving stack in Phase 7.
serve:
	@python -c "print('Not implemented yet (Phase 7)')"

# load-test: Reserved for the Locust load-test workflow in Phase 8.
load-test:
	@python -c "print('Not implemented yet (Phase 8)')"

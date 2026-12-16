.DEFAULT_GOAL := help

.PHONY: help setup lint format test clean data mlflow-up train-sft train-dpo eval export serve load-test

# model: Evaluation baseline module to run, such as zero_shot or few_shot.
model ?= zero_shot

# mode: Hydra resource mode used by evaluation; smoke is the safe default.
mode ?= smoke

# train_overrides: Optional Hydra overrides appended to the SFT command.
train_overrides ?=

# help: List every available Make target and its description.
help:
	@python -c "print('Usage: make <target>\n\nTargets:\n  help         List all targets\n  setup        Install the project with development dependencies\n  lint         Run Ruff, Black checks, and mypy\n  format       Format Python code with Ruff and Black\n  test         Run the pytest test suite\n  clean        Remove caches and generated Python/build files\n  data         Reproduce the configured data pipeline with DVC\n  mlflow-up    Start the local MLflow tracking server\n  	train-sft    Run supervised fine-tuning (mode=smoke or full)\n  train-dpo    Not implemented yet (Phase 6)\n  	eval         Run a baseline (model=zero_shot, few_shot, or classical; mode=smoke)\n  export       Not implemented yet (Phase 7)\n  serve        Not implemented yet (Phase 7)\n  load-test    Not implemented yet (Phase 8)')"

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

# train-sft: Run supervised fine-tuning with the selected Hydra mode.
train-sft:
	python -m shoptune.train.sft mode=$(mode) $(train_overrides)

# train-dpo: Reserved for DPO implementation in Phase 6.
train-dpo:
	@python -c "print('Not implemented yet (Phase 6)')"

# eval: Run a baseline and refresh reports/results.md plus task comparison charts.
eval:
	python -m shoptune.baselines.$(model) mode=$(mode)
	python -m shoptune.eval.report

# export: Reserved for model export and quantization in Phase 7.
export:
	@python -c "print('Not implemented yet (Phase 7)')"

# serve: Reserved for the vLLM and API serving stack in Phase 7.
serve:
	@python -c "print('Not implemented yet (Phase 7)')"

# load-test: Reserved for the Locust load-test workflow in Phase 8.
load-test:
	@python -c "print('Not implemented yet (Phase 8)')"

.DEFAULT_GOAL := help

.PHONY: help setup lint format test docs-check clean data mlflow-up train-sft train-dpo eval compare regression-check forgetting export serve serve-cpu load-test load-catalog postgres-up monitoring-up drift-check gate promote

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

# candidate: Candidate metrics.json path or directory used by the quality gate.
candidate ?=

# candidate_version: MLflow model version to promote after a successful gate.
candidate_version ?=

# production_metrics: Optional local metrics.json fallback for production comparisons.
production_metrics ?=

# help: List every available Make target and its description.
help:
	@python -c "print('Usage: make <target>'); print('Targets: help, setup, lint, format, test, clean, data, mlflow-up, train-sft, train-dpo, eval, compare, regression-check, forgetting, export, serve, serve-cpu, load-test, load-catalog, postgres-up, monitoring-up, drift-check, gate, promote'); print('serve: Start the API with vLLM; serve-cpu: Start the API with llama.cpp')"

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

# docs-check: Validate relative Markdown links and unresolved placeholder markers.
docs-check:
	python scripts/docs_check.py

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

# monitoring-up: Start the API, Prometheus scraper, and provisioned Grafana dashboard.
monitoring-up:
	docker compose up -d api prometheus grafana

# drift-check: Compare recent feedback JSONL records with the training input distribution.
drift-check:
	python -m shoptune.monitoring.drift

# gate: Compare candidate metrics against tagged or local production metrics.
gate:
	python -m shoptune.eval.regression_gate gate --candidate "$(candidate)" $(if $(production_metrics),--production-metrics "$(production_metrics)",)

# promote: Promote candidate_version to production only if its MLflow metrics pass the gate.
promote:
	python -m shoptune.eval.regression_gate promote --version "$(candidate_version)" $(if $(production_metrics),--production-metrics "$(production_metrics)",)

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

# serve: Start the API, GPU vLLM server, and supporting services.
serve:
	docker compose up --build -d

# serve-cpu: Start the API with llama.cpp instead of the default vLLM service.
serve-cpu:
	docker compose --profile cpu up --build -d api llama-cpp postgres redis mlflow

# load-test: Run 1, 8, and 32 Locust users for 60 seconds each and save reports/load CSVs.
load-test:
	bash scripts/run_load_test.sh

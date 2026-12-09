.DEFAULT_GOAL := help

.PHONY: help setup lint format test clean data train-sft train-dpo eval export serve load-test

# help: List every available Make target and its description.
help:
	@python -c "print('Usage: make <target>\n\nTargets:\n  help         List all targets\n  setup        Install the project with development dependencies\n  lint         Run Ruff, Black checks, and mypy\n  format       Format Python code with Ruff and Black\n  test         Run the pytest test suite\n  clean        Remove caches and generated Python/build files\n  data         Not implemented yet (Phase 2)\n  train-sft    Not implemented yet (Phase 4)\n  train-dpo    Not implemented yet (Phase 6)\n  eval         Not implemented yet (Phase 3)\n  export       Not implemented yet (Phase 7)\n  serve        Not implemented yet (Phase 7)\n  load-test    Not implemented yet (Phase 8)')"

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

# data: Reserved for the data pipeline implemented in Phase 2.
data:
	@python -c "print('Not implemented yet (Phase 2)')"

# train-sft: Reserved for SFT implementation in Phase 4.
train-sft:
	@python -c "print('Not implemented yet (Phase 4)')"

# train-dpo: Reserved for DPO implementation in Phase 6.
train-dpo:
	@python -c "print('Not implemented yet (Phase 6)')"

# eval: Reserved for the evaluation harness and baselines in Phase 3.
eval:
	@python -c "print('Not implemented yet (Phase 3)')"

# export: Reserved for model export and quantization in Phase 7.
export:
	@python -c "print('Not implemented yet (Phase 7)')"

# serve: Reserved for the vLLM and API serving stack in Phase 7.
serve:
	@python -c "print('Not implemented yet (Phase 7)')"

# load-test: Reserved for the Locust load-test workflow in Phase 8.
load-test:
	@python -c "print('Not implemented yet (Phase 8)')"

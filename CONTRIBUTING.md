# Contributing

## Setup

Use the Python version declared in `pyproject.toml`, then install the development extras:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

Activate `.venv` using the command for your shell before running project commands.

## Useful Make targets

- `make lint` checks Ruff, Black, and mypy.
- `make format` applies Ruff and Black formatting.
- `make test` runs the test suite.
- `make docs-check` validates Markdown links and placeholder wording.
- `make data` reproduces the configured DVC data pipeline.
- `make train-sft mode=smoke` runs the smoke SFT path when its optional training dependencies are installed.

## Commit style

Use a short Conventional Commit subject with a scope when useful, for example:

```text
docs: clarify setup instructions
feat(api): add request metrics
fix(data): preserve product groups in splits
```

Keep changes focused, describe user-visible behavior in the pull request, and include relevant test or documentation-check results.

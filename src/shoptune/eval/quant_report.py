"""Evaluate merged, AWQ, and GGUF exports on the held-out test split."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from shoptune.eval.models import HFLocalModel, OpenAICompatModel, TextModel
from shoptune.eval.run import run_evaluation
from shoptune.utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MERGED = PROJECT_ROOT / "outputs/export/merged"
DEFAULT_AWQ = PROJECT_ROOT / "outputs/export/awq"
DEFAULT_GGUF = PROJECT_ROOT / "outputs/export/gguf/model-Q4_K_M.gguf"
DEFAULT_REPORT = PROJECT_ROOT / "reports/quantization.md"
SMOKE_LIMIT = 20

# Metric paths are relative to the evaluation runner's `tasks` object.
MAIN_METRICS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    ("A", "Exact match", ("attribute_extraction", "exact_match_rate"), True),
    (
        "B",
        "Accuracy",
        (
            "search_relevance",
            "classification_on_valid_predictions",
            "accuracy",
        ),
        True,
    ),
    (
        "B",
        "Macro F1",
        (
            "search_relevance",
            "classification_on_valid_predictions",
            "macro_f1",
        ),
        True,
    ),
    (
        "B",
        "NDCG@10",
        (
            "search_relevance",
            "classification_on_valid_predictions",
            "ndcg_at_10",
        ),
        True,
    ),
    ("C", "Faithfulness", ("grounded_qa", "faithfulness"), True),
    ("C", "Correct refusal", ("grounded_qa", "correct_refusal_rate"), True),
    ("C", "False refusal", ("grounded_qa", "false_refusal_rate"), False),
)


def _metric_value(metrics: Mapping[str, Any], path: Sequence[str]) -> float | None:
    value: Any = metrics.get("tasks", {})
    for part in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    if isinstance(value, Mapping):
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _model_size_bytes(model_path: Path) -> int:
    """Read export metadata when available, otherwise measure model files."""
    metadata_path = (
        model_path / "metadata.json" if model_path.is_dir() else model_path.parent / "metadata.json"
    )
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        size = metadata.get("file_size_bytes") if isinstance(metadata, dict) else None
        if isinstance(size, int) and not isinstance(size, bool) and size >= 0:
            return size
    if model_path.is_file():
        return model_path.stat().st_size
    if model_path.is_dir():
        return sum(path.stat().st_size for path in model_path.rglob("*") if path.is_file())
    raise FileNotFoundError(f"Exported model path does not exist: {model_path}")


def _format_percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _format_number(value: float | None, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.2f}{suffix}"


def _render_report(
    records: Sequence[Mapping[str, Any]],
    *,
    limit: int | None,
    seed: int,
) -> str:
    baseline = next((record for record in records if record["variant"] == "merged-bf16"), None)
    if baseline is None:
        raise ValueError("Quantization report requires a merged-bf16 baseline")

    lines = [
        "# Quantization evaluation",
        "",
        "All variants were evaluated with the ShopTune evaluation runner on the **test** split, "
        f"using seed {seed}" + (f" and a limit of {limit} examples" if limit else "") + ".",
        "",
        "## Main task metrics and serving measurements",
        "",
        "Scores are proportions shown as percentages. Latency and throughput are measured by the "
        "same runner for each request; file size is read from export metadata when available.",
        "",
        "| Variant | A exact match | B accuracy | B macro F1 | B NDCG@10 | C faithfulness | "
        "C correct refusal | C false refusal | Size (GiB) | Tokens/sec | p95 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    columns = (
        ("A", "Exact match"),
        ("B", "Accuracy"),
        ("B", "Macro F1"),
        ("B", "NDCG@10"),
        ("C", "Faithfulness"),
        ("C", "Correct refusal"),
        ("C", "False refusal"),
    )
    for record in records:
        metrics = record["metrics"]
        cells = [f"{record['variant']} ({record.get('model_name', '')})"]
        for task, label in columns:
            metric = next(item for item in MAIN_METRICS if item[0] == task and item[1] == label)
            cells.append(_format_percent(_metric_value(metrics, metric[2])))
        system = metrics.get("system", {})
        size_gib = int(record["file_size_bytes"]) / (1024**3)
        cells.extend(
            [
                f"{size_gib:.3f}",
                _format_number(_metric_value({"tasks": system}, ("mean_tokens_per_second",))),
                _format_number(_metric_value({"tasks": system}, ("latency_p95_seconds",))),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Quality change versus merged bf16",
            "",
            "Loss is calculated in percentage points as bf16 minus the variant for "
            "higher-is-better "
            "metrics. For false-refusal rate, a rise is counted as a loss. Negative values mean "
            "the quantized variant improved on that metric.",
            "",
            "| Variant | Task | Metric | Quality loss (points) |",
            "|---|---|---|---:|",
        ]
    )
    baseline_metrics = baseline["metrics"]
    for record in records:
        if record is baseline:
            continue
        for task, label, path, higher_is_better in MAIN_METRICS:
            baseline_value = _metric_value(baseline_metrics, path)
            variant_value = _metric_value(record["metrics"], path)
            if baseline_value is None or variant_value is None:
                loss = "—"
            else:
                difference = (
                    baseline_value - variant_value
                    if higher_is_better
                    else variant_value - baseline_value
                )
                loss = f"{difference * 100:.2f}"
            lines.append(f"| {record['variant']} | {task} | {label} | {loss} |")
    lines.extend(
        [
            "",
            "## How to read this comparison",
            "",
            "Compare the measured quality loss with the reduction in model size and serving "
            "latency. "
            "Choose a quantized variant when its savings matter for the target hardware and its "
            "quality changes remain acceptable on these held-out tasks. Recheck important "
            "regressions "
            "on a larger test run before shipping.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_variants(
    config: DictConfig,
    *,
    merged_path: str | Path = DEFAULT_MERGED,
    awq_path: str | Path = DEFAULT_AWQ,
    gguf_path: str | Path = DEFAULT_GGUF,
    gguf_api_base: str,
    gguf_model_name: str = "gguf",
    limit: int | None = None,
    reports_dir: str | Path = PROJECT_ROOT / "reports/runs/quantization",
    report_path: str | Path = DEFAULT_REPORT,
    runner: Callable[..., dict[str, Any]] = run_evaluation,
    model_factory: Callable[[DictConfig], TextModel] | None = None,
) -> Path:
    """Run all three exports through the common test-split evaluation runner."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer")
    paths = {
        "merged-bf16": Path(merged_path).expanduser().resolve(),
        "awq": Path(awq_path).expanduser().resolve(),
        "gguf-q4_k_m": Path(gguf_path).expanduser().resolve(),
    }
    for variant, path in paths.items():
        if not path.exists():
            command = (
                "Run `python -m shoptune.serve.export gguf` first, or pass its actual output "
                "file with `--gguf PATH`."
                if variant == "gguf-q4_k_m"
                else f"Create this variant with the export workflow before evaluating it: {path}"
            )
            raise FileNotFoundError(f"{variant} export not found: {path}. {command}")
    if not isinstance(gguf_api_base, str) or not gguf_api_base.strip():
        raise ValueError("A llama.cpp OpenAI-compatible server URL is required for GGUF evaluation")

    records: list[dict[str, Any]] = []
    for variant, path in paths.items():
        variant_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        if not isinstance(variant_config, DictConfig):
            raise TypeError("Resolved evaluation config must be a mapping")
        processed_dir_value = OmegaConf.select(variant_config, "data.processed_dir")
        if isinstance(processed_dir_value, str):
            processed_dir = Path(processed_dir_value).expanduser()
            if not processed_dir.is_absolute():
                variant_config.data.processed_dir = str((PROJECT_ROOT / processed_dir).resolve())
        variant_config.eval.split = "test"
        if variant == "gguf-q4_k_m":
            variant_config.model.backend = "openai_compat"
            variant_config.model.name = gguf_model_name
            variant_config.model.api_base = gguf_api_base
            variant_config.model.adapter_path = None
        else:
            variant_config.model.backend = "hf"
            variant_config.model.name = str(path)
            variant_config.model.adapter_path = None
        variant_model = (
            model_factory(variant_config)
            if model_factory is not None
            else (
                OpenAICompatModel(variant_config)
                if variant == "gguf-q4_k_m"
                else HFLocalModel(variant_config)
            )
        )
        metrics = runner(
            variant_config,
            variant_model,
            split="test",
            limit=limit,
            reports_dir=reports_dir,
        )
        records.append(
            {
                "variant": variant,
                "model_name": str(variant_config.model.name),
                "path": str(path),
                "file_size_bytes": _model_size_bytes(path),
                "metrics": metrics,
            }
        )

    report = _render_report(records, limit=limit, seed=int(config.eval.seed))
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return destination.resolve()


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare merged bf16, AWQ, and GGUF exports on the test split."
    )
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--limit", type=int, help="Limit test examples (smoke defaults to 20).")
    parser.add_argument("--merged", type=Path, default=DEFAULT_MERGED)
    parser.add_argument("--awq", type=Path, default=DEFAULT_AWQ)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument(
        "--llama-server-url",
        default="http://localhost:8080/v1",
        help="Base URL for llama.cpp's OpenAI-compatible server.",
    )
    parser.add_argument(
        "--gguf-model-name",
        default="gguf",
        help="Model alias configured on llama-server (for example with --alias gguf).",
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    arguments = parser.parse_args(argv)
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a positive integer")
    if arguments.mode == "smoke" and arguments.limit is None:
        arguments.limit = SMOKE_LIMIT
    return arguments


def main(argv: Sequence[str] | None = None) -> None:
    """Load the selected resource mode and write the quantization comparison."""
    arguments = _parse_arguments(argv)
    config = load_config([f"mode={arguments.mode}"])
    try:
        report_path = evaluate_variants(
            config,
            merged_path=arguments.merged,
            awq_path=arguments.awq,
            gguf_path=arguments.gguf,
            gguf_api_base=arguments.llama_server_url,
            gguf_model_name=arguments.gguf_model_name,
            limit=arguments.limit,
            report_path=arguments.report,
        )
    except Exception as exc:
        raise SystemExit(f"Quantization evaluation failed: {exc}") from None
    print(f"Quantization report written to: {report_path}")


if __name__ == "__main__":
    main()

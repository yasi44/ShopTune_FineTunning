"""Export a selected PEFT adapter as a standalone bf16 Transformers model."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from omegaconf import DictConfig, OmegaConf

from shoptune.utils.config import load_config
from shoptune.utils.run_info import get_git_commit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs/export/merged"
AWQ_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs/export/awq"
GGUF_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs/export/gguf"
# Default calibration examples are read only from the training split.
DEFAULT_TRAIN_DATA_PATH = PROJECT_ROOT.joinpath("data", "processed", "train.jsonl")
CALIBRATION_SAMPLES = 128
app = typer.Typer(no_args_is_help=True)


def _validate_adapter_directory(adapter_path: str | Path) -> Path:
    path = Path(adapter_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {path}")
    if not (path / "adapter_config.json").is_file():
        raise ValueError(f"Adapter directory is missing adapter_config.json: {path}")
    return path.resolve()


def _download_registry_adapter(adapter_reference: str) -> tuple[Path, str]:
    """Download an adapter version from MLflow, accepting name or name@version."""
    if "@" in adapter_reference:
        model_name, requested_version = adapter_reference.rsplit("@", maxsplit=1)
        if not requested_version:
            raise ValueError("An explicit registry reference must use name@version")
    else:
        model_name, requested_version = adapter_reference, None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_name):
        raise ValueError("Registry references must be a model name or name@version")

    from shoptune.train.registry import _configure_mlflow

    mlflow = _configure_mlflow()
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise ImportError(
            'Registry export requires `python -m pip install -e ".[train]"`.'
        ) from exc

    versions = MlflowClient().search_model_versions(f"name='{model_name}'")
    if requested_version is not None:
        candidates = [version for version in versions if str(version.version) == requested_version]
    else:
        candidates = list(versions)
    if not candidates:
        suffix = f" version {requested_version}" if requested_version else ""
        raise ValueError(f"No MLflow registry model found for {model_name!r}{suffix}")
    selected = max(candidates, key=lambda version: int(version.version))
    local_path = mlflow.artifacts.download_artifacts(artifact_uri=selected.source)
    resolved_path = _validate_adapter_directory(local_path)
    return resolved_path, f"{model_name}@{selected.version}"


def resolve_adapter_reference(adapter_reference: str) -> tuple[Path, str]:
    """Resolve a local path first, otherwise download a named MLflow model version."""
    path = Path(adapter_reference).expanduser()
    if not path.is_absolute() and not path.is_dir():
        project_path = PROJECT_ROOT / path
        if project_path.is_dir():
            path = project_path
    if path.is_dir():
        return _validate_adapter_directory(path), str(path.resolve())
    return _download_registry_adapter(adapter_reference)


def merge_adapter_model(base_model: Any, adapter_path: str | Path) -> Any:
    """Load a saved PEFT adapter and merge its update into the supplied base model."""
    adapter_directory = _validate_adapter_directory(adapter_path)
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError(
            'Adapter merging requires `python -m pip install -e ".[train]"`.'
        ) from exc
    policy = PeftModel.from_pretrained(
        base_model,
        str(adapter_directory),
        is_trainable=False,
    )
    return policy.merge_and_unload(safe_merge=True)


def _configuration_hash(config: DictConfig, adapter_reference: str) -> str:
    config_data = OmegaConf.to_container(config, resolve=True)
    canonical = json.dumps(
        {
            "config": config_data,
            "adapter_reference": adapter_reference,
            "merge_dtype": "bfloat16",
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _adapter_base_model(adapter_path: Path) -> str:
    adapter_config_path = adapter_path / "adapter_config.json"
    try:
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read PEFT adapter config: {adapter_config_path}") from exc
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError(
            f"Adapter config must define base_model_name_or_path: {adapter_config_path}"
        )
    return base_model.strip()


def _write_metadata(
    *,
    base_model: str,
    adapter_reference: str,
    config_hash: str,
    git_hash: str,
    output_directory: Path,
) -> Path:
    metadata = {
        "base_model": base_model,
        "adapter_reference": adapter_reference,
        "git_hash": git_hash,
        "config_hash": config_hash,
        "merge_dtype": "bfloat16",
    }
    metadata_path = output_directory / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata_path


def merge_adapter(
    adapter_reference: str,
    *,
    config: DictConfig,
    output_directory: str | Path = OUTPUT_DIRECTORY,
) -> Path:
    """Load bf16 base weights, merge an adapter, and save a separate model copy."""
    adapter_path, resolved_reference = resolve_adapter_reference(adapter_reference)
    base_model_name = _adapter_base_model(adapter_path)
    trust_remote_code = bool(OmegaConf.select(config, "model.trust_remote_code", default=False))
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError('Model export requires `python -m pip install -e ".[train]"`.') from exc

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=trust_remote_code,
    )
    merged_model = merge_adapter_model(base_model, adapter_path)

    destination = Path(output_directory).expanduser()
    if not destination.is_absolute():
        destination = PROJECT_ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    _write_metadata(
        base_model=base_model_name,
        adapter_reference=resolved_reference,
        config_hash=_configuration_hash(config, resolved_reference),
        git_hash=get_git_commit(PROJECT_ROOT),
        output_directory=destination,
    )
    return destination.resolve()


def _directory_size_bytes(directory: Path) -> int:
    """Sum output file sizes, including sharded model files."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def _write_quantization_metadata(
    *,
    merged_directory: Path,
    output_directory: Path,
    method: str,
    export_time_seconds: float,
    tool: str,
) -> Path:
    """Copy merge provenance and record the quantized artifact's size and duration."""
    metadata_path = merged_directory / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Merged model metadata is missing at {metadata_path}; run `make export` first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(
        {
            "quantization": method,
            "quantization_tool": tool,
            "export_time_seconds": round(export_time_seconds, 3),
            "file_size_bytes": _directory_size_bytes(output_directory),
        }
    )
    result_path = output_directory / "metadata.json"
    result_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result_path


def _calibration_texts(train_path: Path, sample_count: int, seed: int) -> list[str]:
    """Select a seeded, train-only calibration subset from the processed JSONL split."""
    import random

    if not train_path.is_file():
        raise FileNotFoundError(
            f"Training calibration data not found: {train_path}; run the data pipeline first."
        )
    rows: list[dict[str, Any]] = []
    with train_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {train_path}:{line_number}") from exc
            if row.get("split") != "train":
                continue
            fields = (row.get("system"), row.get("input"), row.get("output"))
            if all(isinstance(field, str) and field.strip() for field in fields):
                rows.append({"text": "\n".join(fields)})
    if not rows:
        raise ValueError(f"No usable train-split rows found in {train_path}")
    sampler = random.Random(seed)
    return [row["text"] for row in sampler.sample(rows, min(sample_count, len(rows)))]


def quantize_awq(
    *,
    merged_directory: str | Path = OUTPUT_DIRECTORY,
    output_directory: str | Path = AWQ_OUTPUT_DIRECTORY,
    train_path: str | Path = "data/processed/train.jsonl",
    sample_count: int = CALIBRATION_SAMPLES,
    seed: int = 42,
) -> Path:
    """Apply calibrated W4A16 AWQ to the merged model using an available CUDA GPU."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "AWQ export requires an available NVIDIA CUDA GPU. Run this command on a CUDA host."
        )
    merged = Path(merged_directory)
    if not merged.is_dir():
        raise FileNotFoundError(
            f"Merged model directory not found: {merged}; run `make export` first."
        )
    if sample_count < 1:
        raise ValueError("Calibration sample count must be at least 1")
    texts = _calibration_texts(Path(train_path), sample_count, seed)
    destination = Path(output_directory)

    try:
        from datasets import Dataset
        from llmcompressor import oneshot  # type: ignore[import-not-found]
        from llmcompressor.modifiers.awq import AWQModifier  # type: ignore[import-not-found]
        from llmcompressor.modifiers.quantization import (  # type: ignore[import-not-found]
            QuantizationModifier,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "AWQ export requires llmcompressor==0.15.0 and the train dependencies. "
            'Install with `python -m pip install -e ".[export-awq]"`.'
        ) from exc

    started = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(merged)
        model = AutoModelForCausalLM.from_pretrained(
            merged,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        calibration_dataset = Dataset.from_dict({"text": texts})
        recipe = [
            AWQModifier(),
            QuantizationModifier(
                targets=["Linear"],
                scheme="W4A16_ASYM",
                ignore=["lm_head"],
            ),
        ]
        oneshot(
            model=model,
            dataset=calibration_dataset,
            recipe=recipe,
            num_calibration_samples=len(texts),
            max_seq_length=512,
            text_column="text",
        )
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination, save_compressed=True)
        tokenizer.save_pretrained(destination)
    except Exception as exc:
        raise RuntimeError(f"AWQ export failed: {exc}") from None

    _write_quantization_metadata(
        merged_directory=merged,
        output_directory=destination,
        method="AWQ W4A16 asymmetric",
        export_time_seconds=time.perf_counter() - started,
        tool="llmcompressor==0.15.0",
    )
    return destination.resolve()


def _llama_cpp_tools(llama_cpp_dir: str | Path | None) -> tuple[Path, Path, str]:
    """Find the llama.cpp HF converter and quantizer from a checkout or PATH."""
    candidate = Path(llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR", "")).expanduser()
    if candidate.is_file() and candidate.name.lower().startswith("llama-server"):
        raise FileNotFoundError(
            "--llama-cpp-dir expects the llama.cpp source/build directory, not llama-server.exe. "
            "The export also needs convert_hf_to_gguf.py and llama-quantize."
        )
    if str(candidate) not in {"", "."}:
        converter = candidate / "convert_hf_to_gguf.py"
        if os.name == "nt":
            binary_names: tuple[str, ...] = (
                "llama-quantize.exe",
                "quantize.exe",
                "llama-quantize",
                "quantize",
            )
        else:
            binary_names = ("llama-quantize", "quantize")
        quantizer = next(
            (
                candidate / "build" / "bin" / name
                for name in binary_names
                if (candidate / "build" / "bin" / name).is_file()
            ),
            None,
        )
        if converter.is_file() and quantizer is not None:
            commit = "unknown"
            try:
                result = subprocess.run(
                    ["git", "-C", str(candidate), "describe", "--tags", "--always"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                commit = result.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
            return converter, quantizer, f"llama.cpp@{commit}"

    converter_in_path = shutil.which("convert_hf_to_gguf.py")
    quantizer_in_path = shutil.which("llama-quantize") or shutil.which("quantize")
    if converter_in_path and quantizer_in_path:
        return Path(converter_in_path), Path(quantizer_in_path), "llama.cpp (PATH version unknown)"
    raise FileNotFoundError(
        "GGUF export requires llama.cpp. Set LLAMA_CPP_DIR to a built llama.cpp checkout "
        "containing convert_hf_to_gguf.py and build/bin/llama-quantize."
    )


def quantize_gguf(
    *,
    merged_directory: str | Path = OUTPUT_DIRECTORY,
    output_directory: str | Path = GGUF_OUTPUT_DIRECTORY,
    llama_cpp_dir: str | Path | None = None,
    threads: int | None = None,
) -> Path:
    """Convert the merged model to GGUF and quantize it to Q4_K_M on CPU."""
    merged = Path(merged_directory).resolve()
    if not merged.is_dir():
        raise FileNotFoundError(
            f"Merged model directory not found: {merged}. First merge a registered adapter or "
            "local adapter directory with `make export export_adapter=<name-or-path>` (or "
            "`python -m shoptune.serve.export merge --adapter <name-or-path>`), then "
            "rerun GGUF export."
        )
    converter, quantizer, tool_version = _llama_cpp_tools(llama_cpp_dir)
    destination = Path(output_directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    intermediate = destination / "model-bf16.gguf"
    result = destination / "model-Q4_K_M.gguf"
    thread_count = max(1, threads or (os.cpu_count() or 1))
    started = time.perf_counter()
    commands = (
        [
            os.environ.get("PYTHON", "python"),
            str(converter),
            str(merged),
            "--outfile",
            str(intermediate),
            "--outtype",
            "bf16",
        ],
        [str(quantizer), str(intermediate), str(result), "Q4_K_M", str(thread_count)],
    )
    try:
        for command in commands:
            subprocess.run(command, check=True, capture_output=True, text=True)
        intermediate.unlink(missing_ok=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"GGUF export tool could not be started: {exc}") from None
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or str(exc)).strip().splitlines()
        message = details[-1] if details else "unknown tool error"
        raise RuntimeError(f"GGUF export failed: {message}") from None

    _write_quantization_metadata(
        merged_directory=merged,
        output_directory=destination,
        method="GGUF Q4_K_M",
        export_time_seconds=time.perf_counter() - started,
        tool=tool_version,
    )
    return result


@app.command()
def merge(
    adapter: Annotated[
        str,
        typer.Option(
            "--adapter",
            help="Local PEFT adapter directory, MLflow registry name, or name@version.",
        ),
    ],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Hydra resource mode included in the export metadata hash."),
    ] = "smoke",
    output_directory: Annotated[
        Path,
        typer.Option("--output", help="Destination directory for the merged model."),
    ] = OUTPUT_DIRECTORY,
) -> None:
    """Merge one LoRA adapter into bf16 base weights and save the serving model."""
    config = load_config([f"mode={mode}"])
    output_path = merge_adapter(adapter, config=config, output_directory=output_directory)
    print(f"Merged model saved to: {output_path}")


@app.command()
def awq(
    merged_directory: Annotated[
        Path,
        typer.Option("--merged", help="Merged Transformers model directory."),
    ] = OUTPUT_DIRECTORY,
    output_directory: Annotated[
        Path,
        typer.Option("--output", help="Destination directory for the AWQ model."),
    ] = AWQ_OUTPUT_DIRECTORY,
    train_path: Annotated[
        Path,
        typer.Option("--train", help="Train-only calibration JSONL path."),
    ] = DEFAULT_TRAIN_DATA_PATH,
    sample_count: Annotated[
        int,
        typer.Option(
            "--calibration-samples", min=1, help="Maximum train rows used for calibration."
        ),
    ] = CALIBRATION_SAMPLES,
    seed: Annotated[int, typer.Option("--seed", help="Seed for calibration row sampling.")] = 42,
) -> None:
    """Quantize the merged model to calibrated 4-bit AWQ weights."""
    try:
        output_path = quantize_awq(
            merged_directory=merged_directory,
            output_directory=output_directory,
            train_path=train_path,
            sample_count=sample_count,
            seed=seed,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"AWQ model saved to: {output_path}")


@app.command()
def gguf(
    merged_directory: Annotated[
        Path,
        typer.Option("--merged", help="Merged Transformers model directory."),
    ] = OUTPUT_DIRECTORY,
    output_directory: Annotated[
        Path,
        typer.Option("--output", help="Destination directory for the Q4_K_M GGUF model."),
    ] = GGUF_OUTPUT_DIRECTORY,
    llama_cpp_dir: Annotated[
        Path | None,
        typer.Option(
            "--llama-cpp-dir", help="Built llama.cpp checkout; defaults to LLAMA_CPP_DIR."
        ),
    ] = None,
    threads: Annotated[
        int | None,
        typer.Option("--threads", min=1, help="CPU threads for llama-quantize."),
    ] = None,
) -> None:
    """Convert the merged model and quantize it to GGUF Q4_K_M."""
    try:
        output_path = quantize_gguf(
            merged_directory=merged_directory,
            output_directory=output_directory,
            llama_cpp_dir=llama_cpp_dir,
            threads=threads,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"GGUF model saved to: {output_path}")


if __name__ == "__main__":
    app()

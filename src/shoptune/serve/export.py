"""Export a selected PEFT adapter as a standalone bf16 Transformers model."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Any

import typer
from omegaconf import DictConfig, OmegaConf

from shoptune.utils.config import load_config
from shoptune.utils.run_info import get_git_commit

OUTPUT_DIRECTORY = Path("outputs/export/merged")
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

    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    _write_metadata(
        base_model=base_model_name,
        adapter_reference=resolved_reference,
        config_hash=_configuration_hash(config, resolved_reference),
        git_hash=get_git_commit(Path(__file__).resolve().parents[3]),
        output_directory=destination,
    )
    return destination.resolve()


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
) -> None:
    """Merge one LoRA adapter into bf16 base weights and save the serving model."""
    config = load_config([f"mode={mode}"])
    output_path = merge_adapter(adapter, config=config)
    print(f"Merged model saved to: {output_path}")


if __name__ == "__main__":
    app()

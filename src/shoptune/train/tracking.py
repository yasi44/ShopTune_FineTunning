"""Track reproducible ShopTune training runs with MLflow.

This module starts MLflow runs, records resolved configuration and environment
metadata, captures the dataset hash from DVC, and exposes helpers for metrics
and artifacts. When no tracking server URI is configured, it uses ./mlruns.

Inputs:
    A resolved Hydra configuration and optional metrics or local artifact files.

Outputs:
    An MLflow run context with parameters, tags, metrics, and artifacts recorded.
"""

import importlib
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf

from shoptune.utils.logging import get_logger
from shoptune.utils.run_info import collect_run_info, get_git_commit

LOGGER = get_logger(__name__)
LOCAL_TRACKING_DIR = "mlruns"
UNAVAILABLE_DVC_HASH = "unavailable"
RUN_INFO_PACKAGES = (
    "hydra-core",
    "omegaconf",
    "structlog",
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "mlflow",
)


def _get_mlflow() -> Any:
    """Import MLflow and explain how to install the optional training extra.

    Args:
        None.

    Returns:
        The imported MLflow module.

    Raises:
        ImportError: If MLflow is not installed.

    Example:
        >>> hasattr(_get_mlflow(), "start_run")
        True
    """
    try:
        return importlib.import_module("mlflow")
    except ImportError as exc:
        raise ImportError(
            'MLflow tracking requires `python -m pip install -e ".[train]"` '
            'or `python -m pip install -e ".[eval-hf]"`.'
        ) from exc


def _repository_root() -> Path:
    """Return the project root containing dvc.lock.

    Args:
        None.

    Returns:
        Absolute ShopTune repository root directory.

    Raises:
        None.

    Example:
        >>> _repository_root().name
        'ShopTune_FineTunning'
    """
    return Path(__file__).resolve().parents[3]


def _dataset_dvc_hash(repository_root: Path) -> str:
    """Read the processed-dataset hash from the DVC split stage lock output.

    Args:
        repository_root: Project root containing dvc.lock.

    Returns:
        DVC output hash for data/processed, or ``"unavailable"`` when no lock
        output exists yet.

    Raises:
        ValueError: If an existing lock file is invalid or unreadable.

    Example:
        >>> _dataset_dvc_hash(Path.cwd())
        'unavailable'
    """
    lock_path = repository_root / "dvc.lock"
    if not lock_path.is_file():
        LOGGER.warning("dvc_lock_missing", path=str(lock_path))
        return UNAVAILABLE_DVC_HASH

    try:
        lock_data = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to read DVC lock file: {lock_path}") from exc

    if not isinstance(lock_data, dict):
        raise ValueError(f"DVC lock file must contain a mapping: {lock_path}")

    stages = lock_data.get("stages", {})
    if not isinstance(stages, dict):
        raise ValueError(f"DVC lock file stages must contain a mapping: {lock_path}")

    split_stage = stages.get("split", {})
    if not isinstance(split_stage, dict):
        raise ValueError(f"DVC split stage must contain a mapping: {lock_path}")

    outputs = split_stage.get("outs", [])
    if not isinstance(outputs, list):
        raise ValueError(f"DVC split stage outputs must be a list: {lock_path}")

    for output in outputs:
        if not isinstance(output, dict):
            continue
        for output_path, metadata in output.items():
            normalized_path = str(output_path).replace("\\", "/").rstrip("/")
            if normalized_path != "data/processed" or not isinstance(metadata, dict):
                continue
            output_hash = metadata.get("md5") or metadata.get("hash")
            if isinstance(output_hash, str) and output_hash:
                return output_hash

    LOGGER.warning("dvc_dataset_hash_missing", path=str(lock_path), stage="split")
    return UNAVAILABLE_DVC_HASH


def _flatten_parameters(value: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested configuration values into MLflow parameter strings.

    Args:
        value: Mapping to flatten.
        prefix: Dot-separated prefix for nested keys.

    Returns:
        Flat mapping whose values are JSON or scalar strings.

    Raises:
        TypeError: If the value cannot be serialized as JSON.

    Example:
        >>> _flatten_parameters({"train": {"epochs": 2}})
        {'train.epochs': '2'}
    """
    flattened: dict[str, str] = {}
    for key, item in value.items():
        parameter_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            flattened.update(_flatten_parameters(item, parameter_key))
        elif isinstance(item, list | tuple):
            flattened[parameter_key] = json.dumps(item, sort_keys=True)
        elif item is None:
            flattened[parameter_key] = "null"
        else:
            flattened[parameter_key] = str(item)
    return flattened


@contextmanager
def start_run(cfg: DictConfig) -> Iterator[Any]:
    """Start an MLflow run and record config, parameters, environment, and tags.

    The ``MLFLOW_TRACKING_URI`` environment variable selects a remote server or
    local store. Without it, a local ``./mlruns`` file store is used.

    Args:
        cfg: Resolved Hydra configuration containing project, mode, and model.

    Yields:
        The active MLflow run.

    Raises:
        ImportError: If MLflow is not installed.
        ValueError: If required config values or DVC lock content are invalid.
        MlflowException: If MLflow rejects run creation or logging.

    Example:
        >>> with start_run(cfg) as run:
        ...     log_step_metrics({"loss": 0.5}, step=1)
    """
    mlflow = _get_mlflow()
    config_data = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config_data, dict):
        raise ValueError("The resolved Hydra config must be a mapping")

    project_name = config_data.get("project_name")
    mode_config = config_data.get("mode")
    model_config = config_data.get("model")
    mode_name = mode_config.get("name") if isinstance(mode_config, dict) else None
    base_model = model_config.get("name") if isinstance(model_config, dict) else None
    if not isinstance(project_name, str) or not project_name:
        raise ValueError("project_name must be a non-empty string")
    if not isinstance(mode_name, str) or not mode_name:
        raise ValueError("mode.name must be a non-empty string")
    if not isinstance(base_model, str) or not base_model:
        raise ValueError("model.name must be a non-empty string")

    configured_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    tracking_uri = configured_tracking_uri or (Path.cwd() / LOCAL_TRACKING_DIR).resolve().as_uri()
    if tracking_uri.startswith("file:"):
        # MLflow 3.x requires an explicit opt-in to continue using local file stores.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(project_name)

    dataset_hash = _dataset_dvc_hash(_repository_root())
    run_info = collect_run_info(RUN_INFO_PACKAGES)
    run_info["git_commit"] = get_git_commit(_repository_root())
    run_info["dataset_dvc_hash"] = dataset_hash

    with mlflow.start_run() as run:
        parameters = {str(key): value for key, value in config_data.items()}
        mlflow.log_params(_flatten_parameters(parameters))
        mlflow.set_tags({"mode": mode_name, "base_model": base_model})
        mlflow.log_param("dataset_dvc_hash", dataset_hash)
        mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "resolved_config.yaml")
        mlflow.log_dict(run_info, "run_info.json")
        LOGGER.info(
            "mlflow_run_started",
            run_id=run.info.run_id,
            tracking_uri=tracking_uri,
            dataset_dvc_hash=dataset_hash,
        )
        yield run


def log_step_metrics(metrics: Mapping[str, float], step: int) -> None:
    """Log a set of training metrics at a specific step.

    Args:
        metrics: Metric names mapped to numeric values.
        step: Non-negative optimizer or evaluation step.

    Returns:
        None.

    Raises:
        ImportError: If MLflow is not installed.
        MlflowException: If no active run exists or metrics cannot be logged.
        ValueError: If step is negative.

    Example:
        >>> log_step_metrics({"train_loss": 0.5}, step=10)
    """
    if step < 0:
        raise ValueError("step must be non-negative")
    _get_mlflow().log_metrics(dict(metrics), step=step)


def log_run_artifact(local_path: str | Path, artifact_path: str | None = None) -> None:
    """Log a local file or directory as an artifact of the active run.

    Args:
        local_path: Existing local file or directory to upload.
        artifact_path: Optional destination directory inside the run artifacts.

    Returns:
        None.

    Raises:
        ImportError: If MLflow is not installed.
        MlflowException: If no active run exists or artifact upload fails.
        FileNotFoundError: If the local path does not exist.

    Example:
        >>> log_run_artifact("reports/metrics.json", artifact_path="reports")
    """
    path = Path(local_path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact path does not exist: {path}")
    _get_mlflow().log_artifact(str(path), artifact_path=artifact_path)

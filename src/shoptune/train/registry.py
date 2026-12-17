"""Register trained LoRA adapters and their evaluation metrics in MLflow."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from shoptune.train.tracking import LOCAL_TRACKING_DIR, _get_mlflow
from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)
MODEL_NAME = "shoptune-sft"


def _configure_mlflow() -> Any:
    """Configure MLflow tracking and a registry-capable local fallback."""
    mlflow = _get_mlflow()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        tracking_uri = (Path.cwd() / LOCAL_TRACKING_DIR).resolve().as_uri()

    if tracking_uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)

    registry_uri = os.environ.get("MLFLOW_REGISTRY_URI", "").strip()
    if not registry_uri:
        registry_uri = tracking_uri
        if tracking_uri.startswith("file:"):
            registry_path = (Path.cwd() / LOCAL_TRACKING_DIR / "registry.db").resolve()
            registry_path.parent.mkdir(parents=True, exist_ok=True)
            registry_uri = f"sqlite:///{registry_path.as_posix()}"
    mlflow.set_registry_uri(registry_uri)
    return mlflow


def _evaluation_metric_tags(metrics: Mapping[str, Any]) -> dict[str, str]:
    """Flatten numeric task/system metrics into readable model-version tags."""
    tags: dict[str, str] = {}

    def add_values(value: Any, prefix: str) -> None:
        if isinstance(value, Mapping):
            metric_value = value.get("value")
            if isinstance(metric_value, int | float) and not isinstance(metric_value, bool):
                tags[prefix] = str(metric_value)
                interval = value.get("ci_95")
                if isinstance(interval, list) and all(
                    isinstance(item, int | float) and not isinstance(item, bool)
                    for item in interval
                ):
                    tags[f"{prefix}.ci_95"] = json.dumps(interval, separators=(",", ":"))
            for key, child in value.items():
                if key not in {"value", "ci_95"}:
                    add_values(child, f"{prefix}.{key}")
        elif isinstance(value, int | float) and not isinstance(value, bool):
            tags[prefix] = str(value)

    for section in ("tasks", "system"):
        section_metrics = metrics.get(section)
        if isinstance(section_metrics, Mapping):
            add_values(section_metrics, f"eval.{section}")
    return tags


def _validate_adapter_directory(adapter_path: str | Path) -> Path:
    """Validate that a path contains a saved PEFT adapter."""
    if not isinstance(adapter_path, str | Path) or not str(adapter_path).strip():
        raise ValueError("adapter_path must be a non-empty path")
    directory = Path(adapter_path).expanduser()
    if not directory.is_dir():
        raise ValueError(f"Adapter directory does not exist: {directory}")
    if not (directory / "adapter_config.json").is_file():
        raise ValueError(f"Adapter directory is missing adapter_config.json: {directory}")
    return directory.resolve()


def _register_in_active_run(
    mlflow: Any,
    adapter_directory: Path,
    eval_metrics: Mapping[str, Any],
    model_name: str,
) -> Any:
    """Log the adapter, register its run artifact, and tag the model version."""
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import ALREADY_EXISTS, RESOURCE_ALREADY_EXISTS, ErrorCode
    from mlflow.tracking import MlflowClient

    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("An active MLflow run is required to register an adapter")

    mlflow.log_artifacts(str(adapter_directory), artifact_path="adapter")
    client = MlflowClient()
    tags = _evaluation_metric_tags(eval_metrics)
    try:
        client.create_registered_model(model_name)
    except MlflowException as exc:
        already_exists = {
            ErrorCode.Name(RESOURCE_ALREADY_EXISTS),
            ErrorCode.Name(ALREADY_EXISTS),
        }
        if exc.error_code not in already_exists:
            raise

    model_version = client.create_model_version(
        name=model_name,
        source=f"runs:/{run.info.run_id}/adapter",
        run_id=run.info.run_id,
        tags=tags,
    )
    LOGGER.info(
        "mlflow_adapter_registered",
        model_name=model_name,
        version=model_version.version,
        run_id=run.info.run_id,
        metric_tag_count=len(tags),
    )
    return model_version


def register_adapter(
    adapter_path: str | Path,
    eval_metrics: Mapping[str, Any],
    *,
    model_name: str = MODEL_NAME,
) -> Any:
    """Log an adapter folder and register it under the requested MLflow model name."""
    directory = _validate_adapter_directory(adapter_path)
    if not isinstance(eval_metrics, Mapping):
        raise ValueError("eval_metrics must be a mapping")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    mlflow = _configure_mlflow()
    if mlflow.active_run() is not None:
        return _register_in_active_run(mlflow, directory, eval_metrics, model_name)

    experiment = mlflow.set_experiment("shoptune")
    with mlflow.start_run(experiment_id=experiment.experiment_id):
        return _register_in_active_run(mlflow, directory, eval_metrics, model_name)


def get_latest_version() -> Any | None:
    """Return the newest registered ``shoptune-sft`` model version, if present."""
    from mlflow.tracking import MlflowClient

    _configure_mlflow()
    versions = MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        return None
    return max(versions, key=lambda version: int(version.version))

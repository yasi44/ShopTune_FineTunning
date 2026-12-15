"""Tests for MLflow run metadata, metrics, and artifact tracking."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from shoptune.train import tracking

mlflow = pytest.importorskip("mlflow")


def test_start_run_logs_resolved_config_metadata_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run metadata, config, metrics, and artifacts persist in local MLflow."""
    tracking_dir = tmp_path / "tracking"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_dir.as_uri())
    lock_root = tmp_path / "repo"
    lock_root.mkdir()
    (lock_root / "dvc.lock").write_text(
        "stages:\n  split:\n    outs:\n      - data/processed:\n          md5: test-dataset-hash\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tracking, "_repository_root", lambda: lock_root)

    cfg = OmegaConf.create(
        {
            "project_name": "tracking-test",
            "mode": {"name": "smoke"},
            "model": {"name": "tiny-test-model"},
            "train": {"epochs": 1, "lora": {"r": 4}},
        }
    )
    local_artifact = tmp_path / "metrics.json"
    local_artifact.write_text('{"score": 0.9}', encoding="utf-8")

    with tracking.start_run(cfg) as run:
        tracking.log_step_metrics({"train_loss": 0.25}, step=3)
        tracking.log_run_artifact(local_artifact, artifact_path="reports")
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient()
    run_data = client.get_run(run_id).data
    assert run_data.params["train.epochs"] == "1"
    assert run_data.params["dataset_dvc_hash"] == "test-dataset-hash"
    assert run_data.tags["mode"] == "smoke"
    assert run_data.tags["base_model"] == "tiny-test-model"
    assert client.get_metric_history(run_id, "train_loss")[-1].step == 3

    artifacts = {item.path for item in client.list_artifacts(run_id)}
    assert "resolved_config.yaml" in artifacts
    assert "run_info.json" in artifacts
    assert "reports" in artifacts
    run_info_path = Path(
        client.download_artifacts(
            run_id,
            "run_info.json",
            dst_path=str(tmp_path / "downloaded"),
        )
    )
    run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    assert run_info["dataset_dvc_hash"] == "test-dataset-hash"


def test_start_run_uses_local_store_without_server_uri(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The absent tracking URI defaults to the current directory's mlruns."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    lock_root = tmp_path / "repo"
    lock_root.mkdir()
    monkeypatch.setattr(tracking, "_repository_root", lambda: lock_root)

    cfg = OmegaConf.create(
        {
            "project_name": "local-tracking-test",
            "mode": {"name": "smoke"},
            "model": {"name": "tiny-test-model"},
            "train": {},
        }
    )

    with tracking.start_run(cfg):
        active_uri = mlflow.get_tracking_uri()

    assert active_uri == (tmp_path / "mlruns").as_uri()
    assert (tmp_path / "mlruns").is_dir()


def test_log_run_artifact_rejects_missing_path(tmp_path: Path) -> None:
    """An invalid local artifact path fails clearly instead of being ignored."""
    missing_path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="Artifact path does not exist"):
        tracking.log_run_artifact(missing_path)

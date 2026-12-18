"""Train a Task C preference adapter with TRL's Direct Preference Optimization.

The SFT adapter is loaded as the trainable starting policy. TRL 1.20 creates a
frozen ``ref`` adapter copy from that pretrained PEFT adapter when ``ref_model``
is ``None``, so both policy and reference begin with identical SFT weights.

Inputs:
    Hydra configuration and processed DPO train/validation JSONL files.

Outputs:
    A run-scoped LoRA adapter, tokenizer, metadata, and MLflow metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from omegaconf import DictConfig, OmegaConf

from shoptune.train.model import load_base_model
from shoptune.train.tracking import log_run_artifact, log_step_metrics, start_run
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger
from shoptune.utils.seed import set_seed

LOGGER = get_logger(__name__)
app = typer.Typer(no_args_is_help=True)


def _configuration_hash(config: DictConfig) -> str:
    """Hash the fully resolved configuration using stable JSON serialization."""
    config_data = OmegaConf.to_container(config, resolve=True)
    serialized = json.dumps(config_data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _dataset_hash(paths: Sequence[Path]) -> str:
    """Hash the exact ordered train and validation files used for this run."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read_preference_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read pair JSONL as mappings without validating it against the Example schema."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid preference JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Preference row at {path}:{line_number} must be an object")
            rows.append(row)
    return rows


def _dpo_records(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_prompt_length: int,
    max_response_length: int,
) -> list[dict[str, str]]:
    """Format stored pairs as chat-template strings and apply component limits."""
    records: list[dict[str, str]] = []
    for row_number, row in enumerate(rows, start=1):
        prompt = row.get("prompt")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"DPO row {row_number} must have non-empty prompt text")
        if not isinstance(chosen, str) or not chosen.strip():
            raise ValueError(f"DPO row {row_number} must have non-empty chosen text")
        if not isinstance(rejected, str) or not rejected.strip():
            raise ValueError(f"DPO row {row_number} must have non-empty rejected text")
        system, separator, user = prompt.partition("\n\n")
        if not separator:
            raise ValueError(f"DPO row {row_number} prompt must separate system and user text")
        conversation = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        rendered_prompt = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
        # Keep the end of the prompt so the question and product evidence survive truncation.
        prompt_ids = prompt_ids[-max_prompt_length:]
        prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)

        def truncate_response(text: str) -> str:
            response_ids = tokenizer.encode(text, add_special_tokens=False)
            return str(
                tokenizer.decode(response_ids[:max_response_length], skip_special_tokens=False)
            )

        records.append(
            {
                "prompt": prompt_text,
                "chosen": truncate_response(chosen),
                "rejected": truncate_response(rejected),
            }
        )
    return records


def _training_arguments(
    config: DictConfig,
    checkpoint_dir: Path,
    *,
    use_bf16: bool,
    use_fp16: bool,
) -> dict[str, Any]:
    """Build the TRL 1.20 DPOConfig values with project-controlled settings."""
    train_config = config.train.dpo
    train_seed = int(train_config.seed)
    return {
        # beta controls how strongly DPO regularizes updates against its frozen SFT reference.
        "beta": float(train_config.beta),
        # output_dir contains resumable checkpoints; the final adapter is saved separately.
        "output_dir": str(checkpoint_dir),
        # The training batch is kept small because DPO forwards chosen and rejected responses.
        "per_device_train_batch_size": int(train_config.per_device_train_batch_size),
        # The eval batch bounds memory while computing held-out pair rewards and loss.
        "per_device_eval_batch_size": int(train_config.per_device_train_batch_size),
        # Accumulation gives a larger effective batch without requiring all pairs in memory.
        "gradient_accumulation_steps": int(train_config.gradient_accumulation_steps),
        # A low optimizer step protects useful SFT behavior while preference updates are applied.
        "learning_rate": float(train_config.learning_rate),
        # One configured pass is the default to limit overfitting to preference pairs.
        "num_train_epochs": float(train_config.epochs),
        # TRL 1.20 applies this combined prompt-plus-response token limit in its collator.
        "max_length": int(train_config.max_length),
        # Evaluate after each epoch so the held-out DPO pairs are monitored throughout training.
        "eval_strategy": "epoch",
        # Save one epoch checkpoint at a time so interrupted runs can be recovered.
        "save_strategy": "epoch",
        # Keep periodic scalar logging frequent enough to inspect preference learning.
        "logging_strategy": "steps",
        # Report every optimizer step because smoke DPO runs can be very short.
        "logging_steps": 1,
        # Keep only two checkpoints to bound storage use.
        "save_total_limit": 2,
        # The explicit callback sends selected metrics to MLflow, avoiding duplicate reporters.
        "report_to": "none",
        # Seed Trainer shuffling, dropout setup, and other Transformers-owned RNGs.
        "seed": train_seed,
        # Seed distributed sampling separately while keeping it aligned with the run seed.
        "data_seed": train_seed,
        # Use bf16 when the GPU supports it to lower activation memory without fp16's narrow range.
        "bf16": use_bf16,
        # Use fp16 only on CUDA devices without bf16 support.
        "fp16": use_fp16,
        # Recompute activations during backpropagation to reduce GPU memory use.
        "gradient_checkpointing": True,
        # Keep gradients available at the embedding input for checkpointed PEFT training.
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        # Do not discard the prompt/completion columns before TRL's preference preprocessing.
        "remove_unused_columns": False,
        # Disable per-example progress output in scripts and Colab logs.
        "disable_tqdm": False,
    }


def _loggable_metrics(logs: Mapping[str, Any]) -> dict[str, float]:
    """Select DPO loss and preference-reward metrics from a Trainer log event."""
    wanted = {"loss", "rewards/margins", "rewards/accuracies", "rewards/chosen", "rewards/rejected"}
    metrics: dict[str, float] = {}
    for raw_name, value in logs.items():
        if raw_name.startswith("eval_"):
            split = "eval"
            name = raw_name.removeprefix("eval_")
        else:
            split = "train"
            name = raw_name
        if name not in wanted or isinstance(value, bool) or not isinstance(value, int | float):
            continue
        numeric_value = float(value)
        if math.isfinite(numeric_value):
            metrics[f"{split}/{name.replace('/', '_')}"] = numeric_value
    return metrics


def _load_trl_components() -> tuple[Any, Any]:
    """Load TRL's dynamic exports while keeping the module importable without train extras."""
    try:
        import trl
    except ImportError as exc:
        raise ImportError(
            "DPO training requires the train extra. Install it with "
            '`python -m pip install -e ".[train]".`'
        ) from exc
    try:
        config_export = "DPOConfig"
        trainer_export = "DPOTrainer"
        return getattr(trl, config_export), getattr(trl, trainer_export)
    except AttributeError as exc:
        raise RuntimeError(
            "Installed TRL must expose DPOConfig and DPOTrainer (TRL >= 1.20)."
        ) from exc


def run_dpo(config: DictConfig) -> Path:
    """Train on preference JSONL, validate on DPO val, and save a run-scoped adapter."""
    dpo_config = config.train.dpo
    seed = int(dpo_config.seed)
    set_seed(seed)

    processed_dir = Path(str(config.data.processed_dir))
    train_path = processed_dir / "dpo_train.jsonl"
    val_path = processed_dir / "dpo_val.jsonl"
    sft_adapter_path = Path(str(dpo_config.sft_adapter_path))
    if not sft_adapter_path.is_dir():
        raise FileNotFoundError(f"SFT adapter directory does not exist: {sft_adapter_path}")
    train_rows = _read_preference_jsonl(train_path)
    val_rows = _read_preference_jsonl(val_path)
    if not train_rows or not val_rows:
        raise ValueError("DPO training and validation JSONL files must both contain pairs")

    dpo_config_class, dpo_trainer_class = _load_trl_components()
    try:
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoTokenizer, TrainerCallback
    except ImportError as exc:
        raise ImportError('DPO training requires `python -m pip install -e ".[train]"`.') from exc

    model_name = str(config.model.name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=OmegaConf.select(config, "model.revision", default=None),
        trust_remote_code=bool(config.model.trust_remote_code),
    )
    if not tokenizer.chat_template:
        raise ValueError(f"Tokenizer for {model_name!r} has no chat template")
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer must define a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = Dataset.from_list(
        _dpo_records(
            train_rows,
            tokenizer,
            max_prompt_length=int(dpo_config.max_prompt_length),
            max_response_length=int(dpo_config.max_response_length),
        )
    )
    eval_dataset = Dataset.from_list(
        _dpo_records(
            val_rows,
            tokenizer,
            max_prompt_length=int(dpo_config.max_prompt_length),
            max_response_length=int(dpo_config.max_response_length),
        )
    )
    model = load_base_model(config)
    policy = PeftModel.from_pretrained(model, str(sft_adapter_path), is_trainable=True)
    policy.config.use_cache = False

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)
    config_hash = _configuration_hash(config)
    dataset_hash = _dataset_hash((train_path, val_path))
    output_root = Path(str(dpo_config.output_dir))

    class MLflowMetricsCallback(TrainerCallback):
        """Forward TRL loss and reward metrics to the active MLflow run."""

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> Any:
            if logs:
                metrics = _loggable_metrics(logs)
                if metrics:
                    log_step_metrics(metrics, step=int(state.global_step))
            return control

    with start_run(config) as run:
        run_id_value = run.info.run_id
        if not isinstance(run_id_value, str) or not run_id_value:
            raise RuntimeError("MLflow returned an invalid run ID")
        run_directory = output_root / run_id_value
        checkpoint_dir = run_directory / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_args = dpo_config_class(
            **_training_arguments(
                config,
                checkpoint_dir,
                use_bf16=use_bf16,
                use_fp16=use_fp16,
            )
        )
        # Passing the pretrained PEFT policy and ref_model=None asks TRL 1.20 to
        # add a frozen "ref" adapter copied from the loaded SFT "default" adapter.
        trainer = dpo_trainer_class(
            model=policy,
            ref_model=None,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            callbacks=[MLflowMetricsCallback()],
        )
        trainer.train()
        evaluation_metrics = trainer.evaluate()
        adapter_dir = run_directory / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        metadata = {
            "base_model_name": model_name,
            "sft_adapter_reference": str(sft_adapter_path.resolve()),
            "trl_reference_adapter": "ref (frozen copy of the loaded SFT adapter)",
            "config_sha256": config_hash,
            "dataset_sha256": dataset_hash,
            "seed": seed,
        }
        metadata_path = adapter_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        log_run_artifact(metadata_path, artifact_path="adapter")
        LOGGER.info(
            "dpo_training_complete",
            run_id=run_id_value,
            adapter_path=str(adapter_dir),
            config_sha256=config_hash,
            dataset_sha256=dataset_hash,
            evaluation_metrics=evaluation_metrics,
        )
    return adapter_dir.resolve()


@app.command()
def train(
    overrides: Annotated[
        list[str] | None,
        typer.Argument(help="Hydra overrides, for example mode=smoke train.dpo.epochs=1."),
    ] = None,
) -> None:
    """Load Hydra DPO config, train the preference adapter, and report its location."""
    config = load_config(["train=dpo", *(overrides or [])])
    adapter_path = run_dpo(config)
    LOGGER.info("dpo_adapter_saved", adapter_path=str(adapter_path))


if __name__ == "__main__":
    app()

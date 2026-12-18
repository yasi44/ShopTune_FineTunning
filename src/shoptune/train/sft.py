"""Run multi-task supervised fine-tuning with TRL's SFTTrainer.

This module seeds the training process, loads task-mixed training examples and
validation examples, formats conversational prompt-completion records for
completion-only loss, and trains a LoRA adapter with early stopping and MLflow
metrics. The adapter and reproducibility metadata are saved under outputs/sft.

Inputs:
    A resolved Hydra configuration, optionally overridden on the Typer CLI.

Outputs:
    A trained adapter directory containing model/tokenizer files and metadata.json.
"""

import hashlib
import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import typer
from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.data.schemas import Example
from shoptune.train.mixing import build_training_dataset
from shoptune.train.tracking import log_run_artifact, start_run
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger
from shoptune.utils.seed import set_seed

LOGGER = get_logger(__name__)


def _required_value(cfg: DictConfig, key: str) -> Any:
    """Return a required value from the resolved configuration.

    Args:
        cfg: Resolved Hydra configuration.
        key: Dot-separated configuration key.

    Returns:
        The value at the requested key.

    Raises:
        ValueError: If the value is missing or null.

    Example:
        >>> _required_value(cfg, "train.seed")
        42
    """
    value = OmegaConf.select(cfg, key)
    if value is None:
        raise ValueError(f"Hydra config must define {key}")
    return value


def _to_prompt_completion(example: Example) -> dict[str, list[dict[str, str]]]:
    """Format one ShopTune example as a conversational prompt-completion pair.

    Keeping the prompt and answer in separate fields lets TRL mask prompt tokens
    from the loss while still applying the model's chat template.

    Args:
        example: Validated unified ShopTune training or validation record.

    Returns:
        A conversational prompt-completion record accepted by SFTTrainer.

    Raises:
        None.

    Example:
        >>> record = _to_prompt_completion(example)
        >>> record["completion"][0]["role"]
        'assistant'
    """
    return {
        "prompt": [
            {"role": "system", "content": example.system},
            {"role": "user", "content": example.input},
        ],
        "completion": [{"role": "assistant", "content": example.output}],
    }


def _configuration_hash(cfg: DictConfig) -> str:
    """Hash the fully resolved config in a stable, machine-independent way.

    Args:
        cfg: Resolved Hydra configuration.

    Returns:
        Lowercase SHA-256 digest of normalized JSON configuration data.

    Raises:
        TypeError: If a resolved config value cannot be represented as JSON.

    Example:
        >>> len(_configuration_hash(cfg))
        64
    """
    config_data = OmegaConf.to_container(cfg, resolve=True)
    serialized = json.dumps(
        config_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _dataset_hash(paths: Sequence[Path]) -> str:
    """Hash the exact processed train and validation files used in this run.

    Args:
        paths: Processed JSONL dataset files, ordered consistently by the caller.

    Returns:
        SHA-256 digest including each file name and its complete bytes.

    Raises:
        OSError: If any dataset file cannot be read.

    Example:
        >>> len(_dataset_hash([Path("data/processed/train.jsonl")]))
        64
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as dataset_file:
            for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _positive_int(cfg: DictConfig, key: str) -> int:
    """Read a strictly positive integer training setting.

    Args:
        cfg: Resolved Hydra configuration.
        key: Dot-separated setting name.

    Returns:
        The validated integer setting.

    Raises:
        ValueError: If the setting is not a positive integer.

    Example:
        >>> _positive_int(cfg, "train.eval_steps")
        50
    """
    value = _required_value(cfg, key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _build_training_arguments(
    cfg: DictConfig,
    checkpoint_dir: Path,
    *,
    world_size: int,
    use_bf16: bool,
    use_fp16: bool = False,
    num_training_examples: int,
) -> dict[str, Any]:
    """Build and validate the commented SFTConfig argument mapping.

    Args:
        cfg: Resolved Hydra configuration containing SFT hyperparameters.
        checkpoint_dir: Directory for periodic trainer checkpoints.
        world_size: Number of distributed training processes.
        use_bf16: Whether the active CUDA device has native bfloat16 support.
        use_fp16: Whether CUDA is available without native bfloat16 support.
        num_training_examples: Number of rows in the task-mixed training dataset.

    Returns:
        Keyword arguments suitable for ``trl.SFTConfig``.

    Raises:
        ValueError: If batch sizes, evaluation intervals, or training values are invalid.

    Example:
        >>> args = _build_training_arguments(
        ...     cfg, Path("checkpoints"), world_size=1, use_bf16=False, num_training_examples=684
        ... )
        >>> args["gradient_accumulation_steps"]
        32
    """
    per_device_batch_size = _positive_int(cfg, "train.per_device_train_batch_size")
    accumulation_steps = _positive_int(cfg, "train.gradient_accumulation_steps")
    effective_batch_size = _positive_int(cfg, "train.effective_batch_size")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if num_training_examples <= 0:
        raise ValueError("num_training_examples must be positive")

    # This invariant prevents silent batch-size changes when switching devices.
    actual_effective_batch = per_device_batch_size * accumulation_steps * world_size
    if actual_effective_batch != effective_batch_size:
        raise ValueError(
            "Configured effective batch size does not match "
            "per-device batch x accumulation steps x world size "
            f"({per_device_batch_size} x {accumulation_steps} x {world_size} "
            f"!= {effective_batch_size})"
        )

    eval_steps = _positive_int(cfg, "train.eval_steps")
    logging_steps = _positive_int(cfg, "train.logging_steps")
    save_total_limit = _positive_int(cfg, "train.save_total_limit")
    epochs = _required_value(cfg, "train.epochs")
    max_steps = _required_value(cfg, "train.max_steps")
    learning_rate = _required_value(cfg, "train.learning_rate")
    warmup_ratio = _required_value(cfg, "train.warmup_ratio")
    max_length = _positive_int(cfg, "train.max_seq_length")
    if isinstance(epochs, bool) or not isinstance(epochs, int | float) or epochs <= 0:
        raise ValueError("train.epochs must be positive")
    if (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or (max_steps != -1 and max_steps <= 0)
    ):
        raise ValueError("train.max_steps must be -1 or a positive integer")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, int | float)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("train.learning_rate must be a finite positive number")
    if (
        isinstance(warmup_ratio, bool)
        or not isinstance(warmup_ratio, int | float)
        or not math.isfinite(warmup_ratio)
        or not 0 <= warmup_ratio < 1
    ):
        raise ValueError("train.warmup_ratio must be in [0, 1)")

    updates_per_epoch = math.ceil(
        num_training_examples / (per_device_batch_size * accumulation_steps * world_size)
    )
    total_training_steps = max_steps if max_steps > 0 else math.ceil(updates_per_epoch * epochs)
    warmup_steps = math.ceil(total_training_steps * warmup_ratio)

    # Compute in mixed precision only when this specific device supports bf16.
    gradient_checkpointing = bool(_required_value(cfg, "train.gradient_checkpointing"))
    packing = bool(_required_value(cfg, "train.packing"))
    seed = _required_value(cfg, "train.seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("train.seed must be an integer")

    # Each argument below is annotated so changes to the trainer setup remain
    # understandable to learners reading the actual training call.
    return {
        # Checkpoints are separated from the final exported adapter directory.
        "output_dir": str(checkpoint_dir),
        # This is the optimizer's peak step size for the trainable LoRA weights.
        "learning_rate": float(learning_rate),
        # Cosine annealing lowers the learning rate smoothly after warmup.
        "lr_scheduler_type": str(_required_value(cfg, "train.lr_scheduler")),
        # TRL's SFTConfig accepts an integer warmup step count, not a ratio.
        "warmup_steps": warmup_steps,
        # This caps how many full passes the trainer makes over the mixed dataset.
        "num_train_epochs": float(epochs),
        # A positive limit makes short smoke checks stop at an exact optimizer step.
        "max_steps": max_steps,
        # One example is processed per device before gradient accumulation.
        "per_device_train_batch_size": per_device_batch_size,
        # This controls validation memory independently from training accumulation.
        "per_device_eval_batch_size": per_device_batch_size,
        # Gradients from this many micro-batches combine before one optimizer update.
        "gradient_accumulation_steps": accumulation_steps,
        # The input and completion are truncated to this maximum token count.
        "max_length": max_length,
        # Packing places multiple short examples into one sequence to reduce padding.
        "packing": packing,
        # Checkpointing recomputes activations during backward to save GPU memory.
        "gradient_checkpointing": gradient_checkpointing,
        # Prompt tokens are context only; only the assistant completion contributes loss.
        "completion_only_loss": True,
        # "steps" evaluates on optimizer-step boundaries rather than epoch boundaries.
        "eval_strategy": "steps",
        # This many completed optimizer updates separate validation passes.
        "eval_steps": eval_steps,
        # Saving on steps keeps the save schedule aligned with validation.
        "save_strategy": "steps",
        # Save at the same steps as eval so early stopping can restore a measured checkpoint.
        "save_steps": eval_steps,
        # Bound disk use while retaining a small set of recent/best checkpoints.
        "save_total_limit": save_total_limit,
        # Restore the checkpoint with the best validation loss after training.
        "load_best_model_at_end": True,
        # Select the validation-loss metric for best-checkpoint selection.
        "metric_for_best_model": "eval_loss",
        # Tell Trainer that decreasing validation loss is an improvement.
        "greater_is_better": False,
        # Emit callback events at optimizer-step intervals.
        "logging_strategy": "steps",
        # This many optimizer updates separate scalar metric log records.
        "logging_steps": logging_steps,
        # Capture initial loss before waiting for a full logging interval.
        "logging_first_step": True,
        # The project callback writes metrics to MLflow; disable duplicate backends.
        "report_to": [],
        # Choose the standard AdamW implementation that supports CPU smoke runs.
        "optim": "adamw_torch",
        # Enable bfloat16 compute only when this CUDA device supports it.
        "bf16": use_bf16,
        # Avoid half precision on CPU and devices without compatible fp16 support.
        "fp16": use_fp16,
        # Maintain a token counter used by our callback to measure throughput.
        "include_num_input_tokens_seen": True,
        # Seed Trainer's internal data shuffling with the project seed.
        "seed": seed,
        # Seed data-sampler operations separately using the same reproducible value.
        "data_seed": seed,
        # Respect the config's explicit policy for model-provided Python code.
        "trust_remote_code": bool(OmegaConf.select(cfg, "model.trust_remote_code", default=False)),
        # Keep conversational columns available for TRL's prompt/completion preparation.
        "remove_unused_columns": False,
        # Keep Trainer memory measurements available alongside the custom callback.
        "skip_memory_metrics": False,
    }


def _create_metrics_callback(torch_module: Any) -> Any:
    """Create a Trainer callback that sends step loss, throughput, and GPU memory to MLflow.

    Args:
        torch_module: Imported PyTorch module used to inspect CUDA memory.

    Returns:
        A Transformers TrainerCallback instance.

    Raises:
        ImportError: If Transformers callbacks are not installed.

    Example:
        >>> callback = _create_metrics_callback(torch)
    """
    from transformers import TrainerCallback

    from shoptune.train.tracking import log_step_metrics

    class MLflowMetricsCallback(TrainerCallback):
        """Log Transformers training events to the active MLflow run."""

        def __init__(self) -> None:
            """Initialize token-throughput timing state."""
            self.started_at: float | None = None
            self.last_log_at: float | None = None
            self.last_token_count = 0

        def on_train_begin(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            """Start wall-clock timing for overall tokens-per-second.

            Args:
                args: Trainer arguments.
                state: Current trainer state.
                control: Trainer control flow object.
                kwargs: Additional Trainer callback context.

            Returns:
                The unchanged Trainer control object.

            Raises:
                None.

            Example:
                Invoked automatically by Transformers before the first training step.
            """
            del args, state, kwargs
            self.started_at = time.perf_counter()
            self.last_log_at = self.started_at
            self.last_token_count = 0
            return control

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> Any:
            """Log numeric Trainer metrics and interval throughput to MLflow.

            Args:
                args: Trainer arguments.
                state: Current step and token counters.
                control: Trainer control flow object.
                logs: Numeric metrics emitted by Trainer, if present.
                kwargs: Additional Trainer callback context.

            Returns:
                The unchanged Trainer control object.

            Raises:
                None.

            Example:
                Invoked automatically whenever Trainer emits a log record.
            """
            del args, kwargs
            metrics: dict[str, float] = {}
            for name, value in (logs or {}).items():
                if isinstance(value, bool) or not isinstance(value, int | float):
                    continue
                if name in {"epoch", "step"}:
                    continue
                metric_name = "train_loss" if name == "loss" else name
                metrics[metric_name] = float(value)

            token_count = getattr(state, "num_input_tokens_seen", 0)
            current_time = time.perf_counter()
            if (
                isinstance(token_count, int)
                and not isinstance(token_count, bool)
                and token_count > self.last_token_count
                and self.last_log_at is not None
            ):
                elapsed = current_time - self.last_log_at
                if elapsed > 0:
                    metrics["tokens_per_second"] = (token_count - self.last_token_count) / elapsed
                self.last_token_count = token_count
                self.last_log_at = current_time

            if torch_module.cuda.is_available():
                metrics["gpu_memory_reserved_gib"] = torch_module.cuda.memory_reserved() / (1024**3)
                metrics["gpu_peak_memory_reserved_gib"] = (
                    torch_module.cuda.max_memory_reserved() / (1024**3)
                )
            if metrics:
                log_step_metrics(metrics, step=state.global_step)
            return control

        def on_train_end(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            """Log total-run throughput and peak reserved GPU memory.

            Args:
                args: Trainer arguments.
                state: Final trainer state, including input-token count.
                control: Trainer control flow object.
                kwargs: Additional Trainer callback context.

            Returns:
                The unchanged Trainer control object.

            Raises:
                None.

            Example:
                Invoked automatically by Transformers after training completes.
            """
            del args, kwargs
            final_metrics: dict[str, float] = {}
            token_count = getattr(state, "num_input_tokens_seen", 0)
            if (
                self.started_at is not None
                and isinstance(token_count, int)
                and not isinstance(token_count, bool)
                and token_count > 0
            ):
                elapsed = time.perf_counter() - self.started_at
                if elapsed > 0:
                    final_metrics["overall_tokens_per_second"] = token_count / elapsed
            if torch_module.cuda.is_available():
                final_metrics["gpu_peak_memory_reserved_gib"] = (
                    torch_module.cuda.max_memory_reserved() / (1024**3)
                )
            if final_metrics:
                log_step_metrics(final_metrics, step=state.global_step)
            return control

    return MLflowMetricsCallback()


def run_sft(cfg: DictConfig) -> Path:
    """Run configured multi-task SFT and save the trained adapter and metadata.

    Args:
        cfg: Resolved Hydra configuration containing model, data, and train settings.

    Returns:
        Absolute path to the saved adapter directory.

    Raises:
        ImportError: If the optional training dependencies are unavailable.
        OSError: If processed datasets or output files cannot be accessed.
        ValueError: If configuration, data, or model tokenizer settings are invalid.
        RuntimeError: If model loading or Trainer execution fails.

    Example:
        >>> adapter_path = run_sft(load_config(["mode=smoke"]))
    """
    seed = _required_value(cfg, "train.seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("train.seed must be an integer")
    set_seed(seed)

    try:
        import torch
        import trl
        from datasets import Dataset
        from transformers import AutoTokenizer, EarlyStoppingCallback

        # TRL exposes these through its lazy module; mypy cannot see its dynamic exports.
        sft_config_name = "SFTConfig"
        sft_trainer_name = "SFTTrainer"
        SFTConfig = getattr(trl, sft_config_name)
        SFTTrainer = getattr(trl, sft_trainer_name)
    except ImportError as exc:
        raise ImportError(
            "SFT requires the optional training dependencies. "
            'Install them with `python -m pip install -e ".[train]"`.'
        ) from exc

    processed_dir_value = _required_value(cfg, "data.processed_dir")
    if not isinstance(processed_dir_value, str) or not processed_dir_value:
        raise ValueError("data.processed_dir must be a non-empty path")
    processed_dir = Path(processed_dir_value)
    train_path = processed_dir / "train.jsonl"
    val_path = processed_dir / "val.jsonl"

    train_examples = build_training_dataset(cfg, train_path)
    val_examples = read_jsonl(val_path)
    if not train_examples:
        raise ValueError(f"Training dataset is empty: {train_path}")
    if not val_examples:
        raise ValueError(f"Validation dataset is empty: {val_path}")

    train_dataset = Dataset.from_list(
        [_to_prompt_completion(example) for example in train_examples]
    )
    eval_dataset = Dataset.from_list([_to_prompt_completion(example) for example in val_examples])
    config_hash = _configuration_hash(cfg)
    dataset_hash = _dataset_hash((train_path, val_path))

    world_size_value = os.environ.get("WORLD_SIZE", "1")
    try:
        world_size = int(world_size_value)
    except ValueError as exc:
        raise ValueError("WORLD_SIZE must be a positive integer") from exc

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)
    output_root = Path(str(_required_value(cfg, "train.output_dir"))) / "sft"
    early_stopping_patience = _positive_int(cfg, "train.early_stopping_patience")
    with start_run(cfg) as run:
        run_id = run.info.run_id
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError("MLflow returned an invalid run ID")
        run_directory = output_root / run_id
        checkpoint_dir = run_directory / "checkpoints"
        adapter_dir = run_directory / "adapter"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        model_name = _required_value(cfg, "model.name")
        revision = OmegaConf.select(cfg, "model.revision", default=None)
        trust_remote_code = bool(OmegaConf.select(cfg, "model.trust_remote_code", default=False))
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            trust_remote_code=trust_remote_code,
        )
        if not tokenizer.chat_template:
            raise ValueError(
                f"Tokenizer for {model_name!r} has no chat template for conversational SFT"
            )
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                raise ValueError("Tokenizer must define a pad token or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
            LOGGER.info("tokenizer_pad_token_set_to_eos", model_name=model_name)

        from shoptune.train.model import attach_lora, load_base_model

        model = attach_lora(load_base_model(cfg), cfg)
        if getattr(model, "config", None) is not None:
            # Caching past keys saves inference time but retains activations SFT needs to recompute.
            model.config.use_cache = False

        training_arguments = _build_training_arguments(
            cfg,
            checkpoint_dir,
            world_size=world_size,
            use_bf16=use_bf16,
            use_fp16=use_fp16,
            num_training_examples=len(train_dataset),
        )
        training_args = SFTConfig(**training_arguments)
        # Use the already prepared PEFT model so SFTTrainer does not wrap it again.
        trainer = SFTTrainer(
            # These validated LoRA weights are the only trainable model parameters.
            model=model,
            # Apply optimizer, scheduler, batches, evaluation, and completion-loss settings.
            args=training_args,
            # Train on the weighted task mixture, not the original imbalanced rows.
            train_dataset=train_dataset,
            # Use held-out rows for periodic eval_loss and early stopping.
            eval_dataset=eval_dataset,
            # Apply the model tokenizer's chat template and provide padding behavior.
            processing_class=tokenizer,
            # Stop on validation-loss plateaus and send metrics to the active MLflow run.
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=early_stopping_patience),
                _create_metrics_callback(torch),
            ],
        )
        trainer.train()
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        metadata = {
            "base_model_name": model_name,
            "config_sha256": config_hash,
            "dataset_sha256": dataset_hash,
        }
        metadata_path = adapter_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        log_run_artifact(metadata_path, artifact_path="adapter")
        LOGGER.info(
            "sft_training_complete",
            run_id=run_id,
            adapter_path=str(adapter_dir),
            config_sha256=config_hash,
            dataset_sha256=dataset_hash,
        )

    return adapter_dir.resolve()


app = typer.Typer(no_args_is_help=True)


@app.command()
def train(
    overrides: Annotated[
        list[str] | None,
        typer.Argument(help="Hydra overrides, for example mode=smoke train.epochs=1."),
    ] = None,
) -> None:
    """Load Hydra overrides and run supervised fine-tuning.

    Args:
        overrides: Hydra-style key=value configuration overrides.

    Returns:
        None.

    Raises:
        ValueError: If a config override or training configuration is invalid.
        ImportError: If optional training dependencies are missing.
        OSError: If datasets or output artifacts cannot be accessed.

    Example:
        ``python -m shoptune.train.sft mode=smoke``
    """
    adapter_path = run_sft(load_config(overrides or []))
    LOGGER.info("sft_adapter_saved", adapter_path=str(adapter_path))


if __name__ == "__main__":
    app()

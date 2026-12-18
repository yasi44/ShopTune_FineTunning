"""Load instruction-tuned base models and attach parameter-efficient LoRA adapters.

This module provides the model setup used before SFT: optional NF4 loading,
LoRA configuration, gradient checkpointing, and trainable-parameter reporting.
It keeps model setup separate from the training loop so both remain testable.

Inputs:
    A resolved Hydra DictConfig containing model and train settings.

Outputs:
    A Transformers causal language model, optionally prepared for 4-bit loading
    and wrapped with a PEFT LoRA adapter.
"""

from typing import Any

from omegaconf import DictConfig, OmegaConf

from shoptune.utils.logging import get_logger

LOGGER = get_logger(__name__)


def _required_value(config: DictConfig, path: str) -> Any:
    """Read a required Hydra value and reject an omitted setting.

    Args:
        config: Resolved Hydra configuration.
        path: Dot-separated configuration path.

    Returns:
        The resolved configuration value.

    Raises:
        ValueError: If the setting is missing.

    Example:
        >>> cfg = OmegaConf.create({"train": {"seed": 42}})
        >>> _required_value(cfg, "train.seed")
        42
    """
    value = OmegaConf.select(config, path)
    if value is None:
        raise ValueError(f"Hydra config must define {path}")
    return value


def _gpu_memory_mib() -> float:
    """Return approximate GPU memory currently reserved, in MiB.

    Args:
        None.

    Returns:
        Reserved CUDA memory in MiB, or 0.0 if CUDA is unavailable.

    Raises:
        None.

    Example:
        >>> isinstance(_gpu_memory_mib(), float)
        True
    """
    try:
        import torch
    except ImportError:
        return 0.0

    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_reserved() / (1024**2))


def load_base_model(cfg: DictConfig) -> Any:
    """Load a causal language model for normal or NF4-quantized training.

    Args:
        cfg: Resolved Hydra configuration containing model and train settings.

    Returns:
        A Transformers PreTrainedModel ready for optional k-bit preparation.

    Raises:
        ImportError: If a required training library is unavailable.
        ValueError: If quantization or model settings are invalid.
        RuntimeError: If the model cannot be loaded.

    Example:
        >>> isinstance(load_base_model(OmegaConf.create({})), object)
        Traceback (most recent call last):  ...
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedModel
    except ImportError as exc:
        raise ImportError(
            "Training model loading requires shoptune[train]. "
            "Install the optional training dependencies first."
        ) from exc

    model_name = _required_value(cfg, "model.name")
    quantization = str(_required_value(cfg, "train.quantization")).lower()
    revision = OmegaConf.select(cfg, "model.revision", default=None)
    trust_remote_code = bool(OmegaConf.select(cfg, "model.trust_remote_code", default=False))

    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model.name must be a non-empty string")
    if quantization not in {"none", "nf4"}:
        raise ValueError("train.quantization must be one of: none, nf4")

    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": trust_remote_code,
    }
    if hasattr(PreTrainedModel, "set_use_kernels"):
        # Optional Hub kernels can require platform-specific packages such as Triton.
        model_kwargs["use_kernels"] = False

    if quantization == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "NF4 quantization requires a CUDA device; "
                "use train.quantization=none for CPU smoke runs."
            )

        # NF4 is an information-friendly 4-bit distribution for pretrained weights.
        # Double quantization also stores the first quantization scale itself in 4 bits.
        # Hardware support requires compute capability 8.0 or newer. In particular,
        # Colab T4 GPUs (7.5) must use fp16 even when PyTorch reports emulated bf16 support.
        supports_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        compute_dtype = torch.bfloat16 if supports_bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs.update(
            {
                "quantization_config": bnb_config,
                "device_map": "auto",
                "torch_dtype": compute_dtype,
            }
        )
    else:
        # Use native bf16 only on compute capability 8.0+; older CUDA GPUs use fp16.
        if torch.cuda.is_available():
            supports_bf16 = torch.cuda.get_device_capability()[0] >= 8
            torch_dtype = torch.bfloat16 if supports_bf16 else torch.float16
        else:
            torch_dtype = torch.float32
        model_kwargs.update({"torch_dtype": torch_dtype})

    model: Any
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    except Exception as exc:
        raise RuntimeError(f"Unable to load base model {model_name!r}") from exc

    if quantization == "nf4":
        try:
            from peft import prepare_model_for_kbit_training

            # K-bit preparation casts selected layers and freezes base parameters
            # safely before LoRA adapters are inserted.
            model = prepare_model_for_kbit_training(model)  # type: ignore[no-untyped-call]
        except ImportError as exc:
            raise ImportError("NF4 loading requires the optional peft dependency.") from exc

    LOGGER.info(
        "base_model_loaded",
        model_name=model_name,
        quantization=quantization,
        gpu_reserved_mib=_gpu_memory_mib(),
    )
    return model


def attach_lora(model: Any, cfg: DictConfig) -> Any:
    """Attach a PEFT LoRA adapter to a causal language model.

    Args:
        model: Loaded Transformers causal language model.
        cfg: Resolved Hydra configuration containing LoRA and training settings.

    Returns:
        A PEFT model with LoRA parameters and enabled gradient checkpointing.

    Raises:
        ImportError: If PEFT is unavailable.
        ValueError: If LoRA settings are missing or invalid.

    Example:
        >>> attach_lora(model, OmegaConf.create({"train": {"lora": {"r": 16}}}))
    """
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "LoRA setup requires shoptune[train]. Install the optional training dependencies first."
        ) from exc

    rank_value = _required_value(cfg, "train.lora.r")
    alpha_value = _required_value(cfg, "train.lora.alpha")
    dropout = float(_required_value(cfg, "train.lora.dropout"))
    target_modules_value = _required_value(cfg, "train.lora.target_modules")

    if isinstance(rank_value, bool) or not isinstance(rank_value, int) or rank_value <= 0:
        raise ValueError("train.lora.r must be a positive integer")
    if isinstance(alpha_value, bool) or not isinstance(alpha_value, int) or alpha_value <= 0:
        raise ValueError("train.lora.alpha must be a positive integer")
    if isinstance(dropout, bool) or not 0.0 <= dropout <= 1.0:
        raise ValueError("train.lora.dropout must be between 0 and 1")
    if OmegaConf.is_config(target_modules_value):
        target_modules_value = OmegaConf.to_container(target_modules_value, resolve=True)
    if not isinstance(target_modules_value, list | tuple):
        raise ValueError("train.lora.target_modules must be a list")

    rank = rank_value
    alpha = alpha_value
    target_modules = [str(module) for module in target_modules_value]
    if not target_modules or any(not module for module in target_modules):
        raise ValueError("train.lora.target_modules must contain non-empty names")

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)

    gradient_checkpointing = bool(
        OmegaConf.select(cfg, "train.gradient_checkpointing", default=True)
    )
    if gradient_checkpointing:
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable()

    trainable_parameters = 0
    total_parameters = 0
    for parameter in peft_model.parameters():
        total_parameters += parameter.numel()
        if parameter.requires_grad:
            trainable_parameters += parameter.numel()

    trainable_percent = (
        100.0 * trainable_parameters / total_parameters if total_parameters > 0 else 0.0
    )
    LOGGER.info(
        "lora_parameters",
        trainable_parameters=trainable_parameters,
        total_parameters=total_parameters,
        trainable_percent=round(trainable_percent, 4),
        gpu_reserved_mib=_gpu_memory_mib(),
    )
    return peft_model

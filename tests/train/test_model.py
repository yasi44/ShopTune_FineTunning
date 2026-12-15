"""Tests for LoRA and base-model setup."""

import pytest
from omegaconf import DictConfig, OmegaConf

from shoptune.train.model import attach_lora


def _tiny_config() -> DictConfig:
    """Create a small LoRA configuration for random-weight tests."""
    return OmegaConf.create(
        {
            "train": {
                "lora": {
                    "r": 4,
                    "alpha": 8,
                    "dropout": 0.05,
                    "target_modules": ["c_attn", "c_proj", "c_fc"],
                },
                "gradient_checkpointing": True,
            }
        }
    )


def test_attach_lora_only_trains_adapter_parameters() -> None:
    """LoRA wrapping leaves only adapter matrices eligible for gradients."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    adapter_model = attach_lora(model, _tiny_config())

    trainable = [
        name for name, parameter in adapter_model.named_parameters() if parameter.requires_grad
    ]
    frozen = [
        name for name, parameter in adapter_model.named_parameters() if not parameter.requires_grad
    ]

    assert trainable
    assert frozen
    assert all("lora_" in name for name in trainable)
    assert all("lora_" not in name for name in frozen)
    assert adapter_model.is_gradient_checkpointing

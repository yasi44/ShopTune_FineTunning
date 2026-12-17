from __future__ import annotations

import copy

import pytest


def test_merge_matches_adapter_outputs(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")

    from shoptune.serve.export import merge_adapter_model

    torch.manual_seed(17)
    config = transformers.GPT2Config(
        vocab_size=31,
        n_positions=16,
        n_embd=16,
        n_layer=1,
        n_head=2,
    )
    base_model = transformers.GPT2LMHeadModel(config).eval()
    adapter_model = peft.get_peft_model(
        copy.deepcopy(base_model),
        peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["c_attn"],
            init_lora_weights=False,
        ),
    ).eval()
    adapter_path = tmp_path / "adapter"
    adapter_model.save_pretrained(adapter_path)

    input_ids = torch.tensor([[1, 3, 5, 7, 9]], dtype=torch.long)
    with torch.inference_mode():
        expected = adapter_model(input_ids=input_ids).logits
        merged = merge_adapter_model(copy.deepcopy(base_model), adapter_path).eval()
        actual = merged(input_ids=input_ids).logits

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

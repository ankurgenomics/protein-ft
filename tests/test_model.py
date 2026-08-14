"""Smoke tests for protein-ft's two adaptation modes. These tests use a tiny,
randomly-initialized ESM config (no network call, no pretrained download) --
they verify the code is wired correctly, not that it performs well. The one
thing worth testing carefully here is the actual experimental claim: that
"frozen" really means frozen (zero gradient into the backbone) and "full
fine-tune" really means every parameter trains. Getting that wrong would
silently invalidate the whole comparison the project is built around.
"""

import torch
from transformers import EsmConfig

from src.model import build_model


def tiny_config() -> EsmConfig:
    return EsmConfig(
        vocab_size=33,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=1,  # ESM2's actual pad token id; required for position-id computation
    )


def test_full_finetune_all_params_trainable():
    model = build_model(tiny_config(), freeze_backbone=False)
    assert model.trainable_parameter_count() == model.total_parameter_count()


def test_frozen_probe_only_head_is_trainable():
    model = build_model(tiny_config(), freeze_backbone=True)
    head_params = sum(p.numel() for p in model.head.parameters())
    assert model.trainable_parameter_count() == head_params
    assert model.trainable_parameter_count() < model.total_parameter_count()


def test_forward_shape():
    model = build_model(tiny_config(), freeze_backbone=False)
    input_ids = torch.randint(0, 33, (4, 20))
    attention_mask = torch.ones(4, 20, dtype=torch.long)
    out = model(input_ids, attention_mask)
    assert out.shape == (4,)


def test_backward_pass_full_finetune_moves_backbone():
    model = build_model(tiny_config(), freeze_backbone=False)
    input_ids = torch.randint(0, 33, (4, 20))
    attention_mask = torch.ones(4, 20, dtype=torch.long)
    target = torch.randn(4)

    out = model(input_ids, attention_mask)
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()

    backbone_grads = [p.grad for p in model.backbone.parameters()]
    assert any(g is not None and g.norm() > 0 for g in backbone_grads), (
        "full fine-tune mode produced no gradient into the backbone"
    )


def test_backward_pass_frozen_probe_backbone_gets_no_grad():
    model = build_model(tiny_config(), freeze_backbone=True)
    input_ids = torch.randint(0, 33, (4, 20))
    attention_mask = torch.ones(4, 20, dtype=torch.long)
    target = torch.randn(4)

    out = model(input_ids, attention_mask)
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()

    for p in model.backbone.parameters():
        assert p.grad is None, "frozen backbone must never accumulate a gradient"

    head_grads = [p.grad for p in model.head.parameters()]
    assert all(g is not None for g in head_grads), "head must receive gradients in both modes"


if __name__ == "__main__":
    test_full_finetune_all_params_trainable()
    test_frozen_probe_only_head_is_trainable()
    test_forward_shape()
    test_backward_pass_full_finetune_moves_backbone()
    test_backward_pass_frozen_probe_backbone_gets_no_grad()
    print("All smoke tests passed.")

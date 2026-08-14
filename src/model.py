"""
protein-ft: full-parameter ESM2 fine-tuning vs. a frozen-embedding linear-probe
baseline, for scalar protein fitness prediction (FLIP: GB1, thermostability).

Two adaptation modes, same backbone, same head shape:
- Full fine-tune: every ESM2 parameter is trainable.
- Frozen probe: the ESM2 backbone is frozen (requires_grad=False, no_grad
  forward pass); only a small regression head trains on top of mean-pooled
  embeddings.

Comparing these two under identical data and protocol is the actual question
this project answers (see README) -- not a demonstration that fine-tuning is
possible.
"""

import torch
import torch.nn as nn
from transformers import EsmConfig, EsmModel


class ProteinFitnessRegressor(nn.Module):
    """Wraps an ESM2 backbone with a small regression head for scalar fitness
    prediction. Backbone can be frozen or fully trainable -- that switch is the
    whole experiment.
    """

    def __init__(self, backbone: EsmModel, freeze_backbone: bool):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            # No grad needed through a frozen backbone at all -- saves memory
            # and compute, not just parameter updates.
            with torch.no_grad():
                out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        # Mean-pool over real (non-padding) tokens only.
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(pooled).squeeze(-1)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(pretrained_name_or_config, freeze_backbone: bool) -> ProteinFitnessRegressor:
    """`pretrained_name_or_config` is either a Hugging Face model name (e.g.
    "facebook/esm2_t6_8M_UR50D") to load real pretrained weights, or an
    EsmConfig to build a randomly initialized backbone -- used for structural
    testing without a network call, see tests/test_model.py.
    """
    if isinstance(pretrained_name_or_config, EsmConfig):
        backbone = EsmModel(pretrained_name_or_config)
    else:
        backbone = EsmModel.from_pretrained(pretrained_name_or_config)
    return ProteinFitnessRegressor(backbone, freeze_backbone=freeze_backbone)

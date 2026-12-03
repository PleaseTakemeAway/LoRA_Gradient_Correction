"""LoRA layer written by hand so that scale, init and dropout are fully controlled.

    W = W0 + s * B @ A,   A in R^{r x n},  B in R^{m x r},  s = alpha / r
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, init: str = "b_zero", dropout: float = 0.0):
        super().__init__()
        m, n = base.weight.shape
        self.weight = base.weight            # W0, frozen
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        kw = dict(device=self.weight.device, dtype=self.weight.dtype)
        self.A = nn.Parameter(torch.empty(rank, n, **kw))
        self.B = nn.Parameter(torch.empty(m, rank, **kw))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.reset(init)

    def reset(self, init: str):
        if init == "b_zero":
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # U(-1/sqrt(n), 1/sqrt(n))
            nn.init.zeros_(self.B)
        elif init == "both_small":
            nn.init.normal_(self.A, std=1e-2)
            nn.init.normal_(self.B, std=1e-2)
        else:
            raise ValueError(init)

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        return out + self.scale * F.linear(F.linear(self.dropout(x), self.A), self.B)

    @torch.no_grad()
    def delta_weight(self):
        return self.scale * self.B @ self.A


def inject_lora(model: nn.Module, targets=("query", "value"), rank=8, alpha=8.0, init="b_zero", dropout=0.0):
    """Freeze `model`, replace every nn.Linear whose attribute name is in `targets`
    by a LoRALinear, and return the new layers in module order."""
    for p in model.parameters():
        p.requires_grad_(False)
    layers = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                layer = LoRALinear(child, rank, alpha, init, dropout)
                setattr(parent, name, layer)
                layers.append(layer)
    return layers

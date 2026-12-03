"""Optimizer construction and the update step, shared by toy and GLUE.

Fixed order:  backward -> correct_ -> clip -> optimizer.step
Weight decay is 0 for A and B in every method.
"""
from __future__ import annotations

import torch

from .correct import correct_


def build_lora_optimizer(cfg, layers):
    groups = [
        {"params": [l.A for l in layers], "lr": cfg.lr},
        {"params": [l.B for l in layers], "lr": cfg.lr * cfg.lr_ratio},
    ]
    if cfg.method == "lora_pro_eqadam":
        # The correction already contains Adam; the parameter update is a plain step.
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.0, weight_decay=0.0)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.0, weight_decay=0.0)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    raise ValueError(cfg.optimizer)


def lora_update(cfg, layers, optimizer, state):
    """Gradients are already in .grad (accumulated if grad_accum > 1).
    `state` is a dict that lives as long as the run."""
    correct_(layers, cfg.method, cfg.delta, state)
    if cfg.clip_norm > 0:
        torch.nn.utils.clip_grad_norm_([p for l in layers for p in (l.A, l.B)], cfg.clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

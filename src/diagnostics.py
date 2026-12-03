"""Per-layer diagnostics, measured on the raw gradients before correction.

The full gradient g = dL/dW comes for free: the forward is W0 x + s B A x, so
dL/dW0 = g. On diagnostic steps we switch requires_grad on for W0 of the chosen
layers (W0 is never registered in an optimizer).
"""
from __future__ import annotations

import torch

from .correct import corrected_grads, equivalent_gradient

DIAG_METHODS = ("vanilla", "scaled_gd", "lora_pro")


def enable_full_grad(layers, on: bool):
    for l in layers:
        l.weight.requires_grad_(on)
        if not on:
            l.weight.grad = None


def _cos(x, y):
    return (x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-300)


def _cond_gram(F):
    """kappa(F^T F) for tall F (or F F^T for wide F) = (sigma_max / sigma_min)^2."""
    sv = torch.linalg.svdvals(F)
    return ((sv[0] / sv[-1]) ** 2).item() if sv[-1] > 0 else float("inf")


def effective_rank(g):
    sv = torch.linalg.svdvals(g)
    p = sv / sv.sum().clamp_min(1e-300)
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


@torch.no_grad()
def layer_diagnostics(layer, delta) -> dict:
    A, B, s = layer.A.detach().double(), layer.B.detach().double(), layer.scale
    g, gA, gB = layer.weight.grad.double(), layer.A.grad.double(), layer.B.grad.double()
    out = {}
    # chain rule consistency: the logged g really is the g behind gA, gB.
    # Normalised by s|B||g| (resp. s|g||A|), the size of the terms, not by |gA|:
    # at a stationary point gA = s B^T g cancels to ~0 and a ratio to |gA| is noise.
    tiny = 1e-300
    out["chain_err_A"] = ((gA - s * B.T @ g).norm() / (s * B.norm() * g.norm()).clamp_min(tiny)).item()
    out["chain_err_B"] = ((gB - s * g @ A.T).norm() / (s * g.norm() * A.norm()).clamp_min(tiny)).item()
    # alignment of each method's equivalent gradient with g, through the real code path
    for m in DIAG_METHODS:
        nA, nB = corrected_grads(A, B, s, gA, gB, m, delta)
        gt = equivalent_gradient(A, B, s, nA, nB)
        out[f"cos_{m}"] = _cos(gt, g).item()
        out[f"relnorm_{m}"] = (gt.norm() / g.norm().clamp_min(1e-300)).item()
    # irreducible residual: exact projectors (pseudo-inverse, no damping)
    PB, PA = B @ torch.linalg.pinv(B), torch.linalg.pinv(A) @ A
    best = PB @ g + g @ PA - PB @ g @ PA
    out["resid_irreducible"] = ((g - best).norm() / g.norm().clamp_min(1e-300)).item()
    out["cos_best"] = _cos(best, g).item()
    out["kappa_BtB"] = _cond_gram(B)
    out["kappa_AAt"] = _cond_gram(A)
    out["normA_over_normB"] = (A.norm() / B.norm()).item() if B.norm() > 0 else float("inf")
    out["normA"], out["normB"] = A.norm().item(), B.norm().item()
    out["erank_g"] = effective_rank(g)
    out["norm_g"] = g.norm().item()
    return out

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
def energy_fraction(sv, k):
    """rho_k: share of the squared singular values of g carried by the top k."""
    e = sv.pow(2)
    return (e[:k].sum() / e.sum().clamp_min(1e-300)).item()


@torch.no_grad()
def step_alignment(layer, w_before, g) -> dict:
    """Alignment of the weight change the optimizer actually made with -g.
    Unlike cos_<method>, this includes Adam's rescaling, LR ratio and clipping."""
    dW = (layer.delta_weight() - w_before).double()
    g = g.double()
    c = _cos(-dW, g).item()
    return {"cos_step": c, "err_step": max(0.0, 1 - c * c) ** 0.5,   # error after the best rescaling of dW
            "norm_step": dW.norm().item(), "erank_step": effective_rank(dW) if dW.norm() > 0 else 0.0}


def layer_diagnostics(layer, delta, lr_ratio=1.0) -> dict:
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
    gn = g.norm().clamp_min(1e-300)
    for m in DIAG_METHODS:
        nA, nB = corrected_grads(A, B, s, gA, gB, m, delta)
        gt = equivalent_gradient(A, B, s, nA, nB)
        out[f"cos_{m}"] = _cos(gt, g).item()
        out[f"relnorm_{m}"] = (gt.norm() / gn).item()
        out[f"err_{m}"] = ((g - gt).norm() / gn).item()          # E_grad, depends on the scale of g~
    # LoRA+ : same raw gradients, B moves lr_ratio times faster (16 if the run itself uses ratio 1)
    lam = lr_ratio if lr_ratio != 1.0 else 16.0
    gt = equivalent_gradient(A, B, s, gA, lam * gB)
    out["cos_lora_plus"] = _cos(gt, g).item()
    out["err_lora_plus"] = ((g - gt).norm() / gn).item()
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
    sv, r = torch.linalg.svdvals(g), A.shape[0]
    out["rho_r"], out["rho_2r"] = energy_fraction(sv, r), energy_fraction(sv, 2 * r)
    out["norm_g"] = g.norm().item()
    return out

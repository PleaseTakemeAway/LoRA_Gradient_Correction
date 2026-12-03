"""Gradient corrections. The ONLY place where the compared methods differ.

Notation (same as LoRA-Pro, arXiv 2407.18242v3, Sec. 2.1):
    W = W0 + s B A,  g = dL/dW,  gA = s B^T g,  gB = s g A^T
    equivalent gradient of an update (gA, gB):  g~ = s (B gA + gB A)

method           transform                                              g~
vanilla          none                                                   s^2 (B B^T g + g A^T A)
lora_plus        none (LR of B is scaled by the optimizer)              -
scaled_gd        gA <- (B^T B)^-1 gA / s^2 ; gB <- gB (A A^T)^-1 / s^2  P_B g + g P_A
lora_pro         as scaled_gd, then gB <- (I - P_B) gB                  P_B g + g P_A - P_B g P_A
lora_pro_x       lora_pro, then gA += X A, gB -= B X (Thm 2.3)          same as lora_pro
lora_pro_eqadam  Algorithm 2 of the paper: Adam moments on g~           (not a linear map of g)

Every inverse carries a damping delta*I. All r x r algebra is done in float64
whatever the dtype of the parameters, then cast back.
"""
from __future__ import annotations

import torch

STATELESS = ("vanilla", "lora_plus", "scaled_gd", "lora_pro", "lora_pro_x")


def equivalent_gradient(A, B, s, gA, gB):
    return s * (B @ gA + gB @ A)


def _gram_inverses(A64, B64, delta):
    """B^T B + delta I, A A^T + delta I and their inverses (float64, r x r).
    inv_ex with check_errors=False never forces a host/device synchronisation."""
    I = torch.eye(A64.shape[-2], device=A64.device, dtype=torch.float64)
    P = B64.mT @ B64 + delta * I
    Q = A64 @ A64.mT + delta * I
    return P, Q, torch.linalg.inv_ex(P).inverse, torch.linalg.inv_ex(Q).inverse


def solve_sylvester_psd(P, Q, C):
    """Solve P X + X Q = C for symmetric positive definite P, Q (r x r)."""
    lp, U = torch.linalg.eigh(P)
    lq, V = torch.linalg.eigh(Q)
    return U @ ((U.mT @ C @ V) / (lp[..., :, None] + lq[..., None, :])) @ V.mT


def _lora_pro(A, B, s, gA, gB, delta, project=True, sylvester=False):
    """Thm 2.1 (X = 0) and optionally Thm 2.3 (X from the Sylvester equation).
    project=False drops the (I - P_B) factor, which gives scaled GD."""
    A64, B64 = A.double(), B.double()
    P, Q, Pi, Qi = _gram_inverses(A64, B64, delta)
    nA = Pi @ gA.double() / s**2
    nB = gB.double() @ Qi / s**2
    if project:
        nB = nB - B64 @ (Pi @ (B64.mT @ nB))
    if sylvester:
        X = solve_sylvester_psd(P, Q, -(nA @ A64.mT))    # rhs = -(1/s^2)(B^T B)^-1 gA A^T
        nA = nA + X @ A64
        nB = nB - B64 @ X
    return nA.to(gA.dtype), nB.to(gB.dtype)


def corrected_grads(A, B, s, gA, gB, method, delta, state=None, betas=(0.9, 0.999), eps=1e-8):
    """Pure function: (A, B, s, raw gA, raw gB) -> (new gA, new gB).
    Every tensor may carry leading batch dimensions (a stack of layers)."""
    if method in ("vanilla", "lora_plus"):
        return gA, gB
    if method == "scaled_gd":
        return _lora_pro(A, B, s, gA, gB, delta, project=False)
    if method == "lora_pro":
        return _lora_pro(A, B, s, gA, gB, delta)
    if method == "lora_pro_x":
        return _lora_pro(A, B, s, gA, gB, delta, sylvester=True)
    if method == "lora_pro_eqadam":
        # Algorithm 2. Moments live on the full m x n equivalent gradient.
        assert state is not None, "lora_pro_eqadam needs a state dict"
        nA, nB = _lora_pro(A, B, s, gA, gB, delta)
        gt = equivalent_gradient(A, B, s, nA, nB)
        if "m" not in state:
            state["m"], state["v"], state["t"] = torch.zeros_like(gt), torch.zeros_like(gt), 0
        state["t"] += 1
        b1, b2 = betas
        state["m"].mul_(b1).add_(gt, alpha=1 - b1)
        state["v"].mul_(b2).addcmul_(gt, gt, value=1 - b2)
        mhat = state["m"] / (1 - b1 ** state["t"])
        vhat = state["v"] / (1 - b2 ** state["t"])
        g_adam = mhat / (vhat.sqrt() + eps)
        return _lora_pro(A, B, s, s * B.mT @ g_adam, s * g_adam @ A.mT, delta, sylvester=True)
    raise ValueError(method)


@torch.no_grad()
def correct_(layers, method, delta, state=None):
    """In-place transform of A.grad / B.grad of every layer. Call between
    backward() and optimizer.step().

    Layers of equal shape and scale are stacked and corrected in one batched
    call, so the cost is a handful of GPU kernels however many layers there are.
    `state` (a dict owned by the caller) is only used by lora_pro_eqadam."""
    if method in ("vanilla", "lora_plus"):
        return
    groups = {}
    for l in layers:
        groups.setdefault((tuple(l.A.shape), tuple(l.B.shape), l.scale), []).append(l)
    for key, ls in groups.items():
        A, B = torch.stack([l.A for l in ls]), torch.stack([l.B for l in ls])
        gA, gB = torch.stack([l.A.grad for l in ls]), torch.stack([l.B.grad for l in ls])
        st = None if state is None else state.setdefault(key, {})
        nA, nB = corrected_grads(A, B, key[2], gA, gB, method, delta, st)
        for i, l in enumerate(ls):
            l.A.grad.copy_(nA[i])
            l.B.grad.copy_(nB[i])

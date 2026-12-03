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


def _gram_inverses(A, B, delta):
    """(B^T B + delta I)^-1 and (A A^T + delta I)^-1 in float64.

    The r x r factorisations run on the CPU: GPU dense solvers cost about a
    millisecond per call whatever the size, which for dozens of layers would
    dominate the step. Only the two r x r matrices cross the device boundary."""
    A64, B64 = A.double(), B.double()
    I = torch.eye(A.shape[0], dtype=torch.float64)
    P = (B64.T @ B64).cpu() + delta * I
    Q = (A64 @ A64.T).cpu() + delta * I
    Pi, Qi = torch.linalg.inv(P), torch.linalg.inv(Q)
    return P, Q, Pi.to(A.device), Qi.to(A.device)


def solve_sylvester_psd(P, Q, C):
    """Solve P X + X Q = C for symmetric positive definite P, Q (r x r)."""
    lp, U = torch.linalg.eigh(P)
    lq, V = torch.linalg.eigh(Q)
    return U @ ((U.T @ C @ V) / (lp[:, None] + lq[None, :])) @ V.T


def _lora_pro(A, B, s, gA, gB, delta, project=True, sylvester=False):
    """Thm 2.1 (X = 0) and optionally Thm 2.3 (X from the Sylvester equation).
    project=False drops the (I - P_B) factor, which gives scaled GD."""
    P, Q, Pi, Qi = _gram_inverses(A, B, delta)
    B64, A64 = B.double(), A.double()
    nA = Pi @ gA.double() / s**2
    nB = gB.double() @ Qi / s**2
    if project:
        nB = nB - B64 @ (Pi @ (B64.T @ nB))
    if sylvester:
        C = -(nA @ A64.T).cpu()                          # rhs = -(1/s^2)(B^T B)^-1 gA A^T
        X = solve_sylvester_psd(P, Q, C).to(A.device)
        nA = nA + X @ A64
        nB = nB - B64 @ X
    return nA.to(gA.dtype), nB.to(gB.dtype)


def corrected_grads(A, B, s, gA, gB, method, delta, state=None, betas=(0.9, 0.999), eps=1e-8):
    """Pure function: (A, B, s, raw gA, raw gB) -> (new gA, new gB)."""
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
        assert state is not None, "lora_pro_eqadam needs a per-layer state dict"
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
        return _lora_pro(A, B, s, s * B.T @ g_adam, s * g_adam @ A.T, delta, sylvester=True)
    raise ValueError(method)


@torch.no_grad()
def correct_(layer, method, delta, state=None):
    """In-place transform of layer.A.grad / layer.B.grad. Call between
    backward() and optimizer.step()."""
    if method in ("vanilla", "lora_plus"):
        return
    A, B = layer.A, layer.B
    nA, nB = corrected_grads(A, B, layer.scale, A.grad, B.grad, method, delta, state)
    A.grad.copy_(nA)
    B.grad.copy_(nB)

"""First-line check of the formulas in src/correct.py. All in float64, delta = 0
unless stated, random A, B, g."""
import json

import pytest
import torch

from src.correct import correct_, corrected_grads, equivalent_gradient, solve_sylvester_psd
from src.lora import LoRALinear
from src.train_toy import run
from src.utils import RunConfig

torch.set_default_dtype(torch.float64)
M, N, R, S = 13, 11, 3, 0.7
TOL = 1e-9


def setup(seed=0):
    g_ = torch.Generator().manual_seed(seed)
    A = torch.randn(R, N, generator=g_)
    B = torch.randn(M, R, generator=g_)
    g = torch.randn(M, N, generator=g_)
    return A, B, g, S * B.T @ g, S * g @ A.T


def proj(A, B):
    return B @ torch.linalg.solve(B.T @ B, B.T), A.T @ torch.linalg.solve(A @ A.T, A)


def eq_grad(A, B, g, method, delta=0.0):
    nA, nB = corrected_grads(A, B, S, S * B.T @ g, S * g @ A.T, method, delta)
    return equivalent_gradient(A, B, S, nA, nB)


def close(x, y):
    return (x - y).norm() <= TOL * (1 + y.norm())


def test_1_chain_rule():
    """autograd gA, gB of the LoRA layer equal s B^T g and s g A^T."""
    torch.manual_seed(0)
    layer = LoRALinear(torch.nn.Linear(N, M, bias=True), R, S * R, init="both_small")
    with torch.no_grad():
        layer.A.normal_(); layer.B.normal_()
    assert layer.scale == pytest.approx(S)
    layer.weight.requires_grad_(True)
    x, y = torch.randn(32, N), torch.randn(32, M)
    (layer(x) - y).pow(2).sum().backward()
    g = layer.weight.grad
    assert close(layer.A.grad, S * layer.B.T @ g)
    assert close(layer.B.grad, S * g @ layer.A.T)


def test_2_scaled_gd():
    A, B, g, gA, gB = setup()
    PB, PA = proj(A, B)
    assert close(eq_grad(A, B, g, "scaled_gd"), PB @ g + g @ PA)
    assert close(eq_grad(A, B, g, "vanilla"), S**2 * (B @ B.T @ g + g @ A.T @ A))


def test_3_lora_pro():
    A, B, g, gA, gB = setup()
    PB, PA = proj(A, B)
    target = PB @ g + g @ PA - PB @ g @ PA
    assert close(eq_grad(A, B, g, "lora_pro"), target)
    # the free X term (Thm 2.3) moves mass between A and B but not the equivalent gradient
    assert close(eq_grad(A, B, g, "lora_pro_x"), target)
    a0, b0 = corrected_grads(A, B, S, gA, gB, "lora_pro", 0.0)
    ax, bx = corrected_grads(A, B, S, gA, gB, "lora_pro_x", 0.0)
    assert (ax - a0).norm() > 1e-3


def test_3b_sylvester_x_is_the_papers_minimiser():
    """Thm 2.3: X minimises ||gA' - gA||^2 + ||gB' - gB||^2 over gA' = a0 + XA, gB' = b0 - BX."""
    A, B, g, gA, gB = setup(1)
    a0, b0 = corrected_grads(A, B, S, gA, gB, "lora_pro", 0.0)
    ax, bx = corrected_grads(A, B, S, gA, gB, "lora_pro_x", 0.0)
    X = torch.linalg.lstsq(A.T, (ax - a0).T).solution.T          # recover X from ax = a0 + X A
    assert close(a0 + X @ A, ax) and close(b0 - B @ X, bx)
    assert close(B.T @ B @ X + X @ A @ A.T, -torch.linalg.solve(B.T @ B, gA) @ A.T / S**2)   # Eq. 15
    obj = lambda X_: (a0 + X_ @ A - gA).norm() ** 2 + (b0 - B @ X_ - gB).norm() ** 2
    gen = torch.Generator().manual_seed(2)
    for _ in range(50):
        assert obj(X + 1e-2 * torch.randn(R, R, generator=gen)) >= obj(X)
    P, Q, C = B.T @ B, A @ A.T, torch.randn(R, R, generator=gen)
    Xs = solve_sylvester_psd(P, Q, C)
    assert close(P @ Xs + Xs @ Q, C)


def test_4_optimality():
    """No perturbation of (gA, gB) brings the equivalent gradient closer to g."""
    A, B, g, gA, gB = setup(3)
    nA, nB = corrected_grads(A, B, S, gA, gB, "lora_pro", 0.0)
    best = (equivalent_gradient(A, B, S, nA, nB) - g).norm()
    gen = torch.Generator().manual_seed(4)
    for scale in (1e-6, 1e-3, 1e-1, 1.0):
        for _ in range(50):
            dA, dB = scale * torch.randn(R, N, generator=gen), scale * torch.randn(M, R, generator=gen)
            assert (equivalent_gradient(A, B, S, nA + dA, nB + dB) - g).norm() >= best - 1e-12
    for m in ("vanilla", "scaled_gd"):   # and the two others are strictly worse
        assert (eq_grad(A, B, g, m) - g).norm() > best + 1e-6


def test_5_rescaling_invariance():
    A, B, g, _, _ = setup(5)
    c = 3.7
    for m in ("scaled_gd", "lora_pro", "lora_pro_x"):
        assert close(eq_grad(A / c, c * B, g, m), eq_grad(A, B, g, m)), m
    v0, v1 = eq_grad(A, B, g, "vanilla"), eq_grad(A / c, c * B, g, "vanilla")
    assert (v0 - v1).norm() > 0.1 * v0.norm()


def test_5b_damping_handles_b_zero():
    """B = 0 (the default init) is singular; with delta > 0 everything stays finite
    and gA stays exactly 0, as it must since gA = s B^T g = 0."""
    A, B, g, _, _ = setup(6)
    B = torch.zeros_like(B)
    for m in ("scaled_gd", "lora_pro", "lora_pro_x"):
        nA, nB = corrected_grads(A, B, S, S * B.T @ g, S * g @ A.T, m, 1e-8)
        assert torch.isfinite(nA).all() and torch.isfinite(nB).all()
        assert nA.abs().max() == 0
        PA = proj(A, torch.randn(M, R))[1]
        assert (equivalent_gradient(A, B, S, nA, nB) - g @ PA).norm() < 1e-6 * g.norm()


def test_5c_eqadam_first_step():
    """Algorithm 2, t = 1: mhat/sqrt(vhat) = sign(g~), so the update is the
    LoRA-Pro projection of sign(g~)."""
    A, B, g, gA, gB = setup(7)
    PB, PA = proj(A, B)
    gt = PB @ g + g @ PA - PB @ g @ PA
    st = {}
    nA, nB = corrected_grads(A, B, S, gA, gB, "lora_pro_eqadam", 0.0, st, eps=0.0)
    sg = torch.sign(gt)
    assert st["t"] == 1
    assert close(equivalent_gradient(A, B, S, nA, nB), PB @ sg + sg @ PA - PB @ sg @ PA)


@pytest.mark.parametrize("method", ["scaled_gd", "lora_pro", "lora_pro_x", "lora_pro_eqadam"])
def test_5d_batched_equals_per_layer(method):
    """correct_ stacks layers; the result must equal correcting each layer alone."""
    torch.manual_seed(0)
    layers = [LoRALinear(torch.nn.Linear(N, M), R, S * R, init="both_small") for _ in range(4)]
    expect = []
    for l in layers:
        with torch.no_grad():
            l.A.normal_(); l.B.normal_()
        l.A.grad, l.B.grad = torch.randn_like(l.A), torch.randn_like(l.B)
        expect.append(corrected_grads(l.A.detach(), l.B.detach(), l.scale, l.A.grad, l.B.grad, method, 1e-6, {}))
    correct_(layers, method, 1e-6, {})
    for l, (eA, eB) in zip(layers, expect):
        assert close(l.A.grad, eA) and close(l.B.grad, eB)


@pytest.mark.parametrize("method,opt", [("vanilla", "sgd"), ("lora_pro", "sgd"), ("scaled_gd", "adamw"),
                                         ("lora_pro_eqadam", "sgd")])
def test_6_reproducibility(tmp_path, method, opt):
    cfg = dict(method=method, optimizer=opt, steps=60, batch_size=64, seed=3, rank=4, alpha=4.0,
               lr=1e-2, diag_every=20, log_every=1, eval_every=20, d=32, n_train=512, n_val=256, noise=0.1)
    curves = []
    for i in range(2):
        p = tmp_path / f"{i}.jsonl"
        run(RunConfig(**cfg), p)
        rows = [json.loads(l) for l in open(p)]
        assert rows[0]["event"] == "config" and rows[-1]["event"] == "final"
        curves.append([r["loss"] for r in rows if r["event"] == "step"])
    assert len(curves[0]) == 60 and curves[0] == curves[1]

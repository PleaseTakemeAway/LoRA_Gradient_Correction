"""Low-rank matrix regression:  y = W* x + eps,  W* = W0 + Delta,  rank(Delta) = r*."""
from __future__ import annotations

import torch


def _orth(rows, cols, gen, dtype):
    q, _ = torch.linalg.qr(torch.randn(max(rows, cols), min(rows, cols), generator=gen, dtype=dtype))
    return q[:rows] if rows >= cols else q.T[:rows]


def make_problem(cfg):
    """Everything is drawn from a generator seeded with cfg.seed, separately from
    the global RNG that drives init and batch order."""
    dtype = getattr(torch, cfg.dtype)
    gen = torch.Generator().manual_seed(10_000 + cfg.seed)
    d, rs = cfg.d, cfg.r_star
    W0 = torch.randn(d, d, generator=gen, dtype=dtype) / d**0.5
    # Delta = U diag(sigma) V^T, sigma geometric from 1 down to 1/sv_decay
    U, V = _orth(d, rs, gen, dtype), _orth(d, rs, gen, dtype)
    expo = torch.linspace(0, 1, rs, dtype=dtype) if rs > 1 else torch.zeros(1, dtype=dtype)
    sigma = cfg.sv_decay ** (-expo)
    Delta = (U * sigma) @ V.T
    # input covariance: eigenvalues geometric from 1 down to 1/x_cond
    Q = _orth(d, d, gen, dtype)
    lam = cfg.x_cond ** (-torch.linspace(0, 1, d, dtype=dtype))
    root = (Q * lam.sqrt()) @ Q.T

    def sample(n):
        X = torch.randn(n, d, generator=gen, dtype=dtype) @ root
        Y = X @ (W0 + Delta).T + cfg.noise * torch.randn(n, d, generator=gen, dtype=dtype)
        return X, Y

    Xtr, Ytr = sample(cfg.n_train)
    Xva, Yva = sample(cfg.n_val)
    return {"W0": W0, "Delta": Delta, "Xtr": Xtr, "Ytr": Ytr, "Xva": Xva, "Yva": Yva, "sigma": sigma}


def mse(pred, y):
    """0.5 * mean over samples of the squared error summed over outputs.
    With this normalisation dL/dW = (W - W*) Sigma_hat (+ noise term)."""
    return 0.5 * (pred - y).pow(2).sum(dim=1).mean()

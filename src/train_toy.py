"""Toy matrix regression run. python -m src.train_toy --config cfg.yaml --out run.jsonl"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn as nn
import yaml

from .diagnostics import enable_full_grad, layer_diagnostics, step_alignment
from .lora import LoRALinear
from .step import build_lora_optimizer, lora_update
from .toy import make_problem, mse
from .utils import JsonlLogger, RunConfig, StepTimer, config_from_dict, peak_memory_mb, set_seed


def run(cfg: RunConfig, out_path):
    torch.set_num_threads(1)
    set_seed(cfg.seed)
    dev = cfg.device
    P = {k: v.to(dev) for k, v in make_problem(cfg).items()}
    base = nn.Linear(cfg.d, cfg.d, bias=False, dtype=P["W0"].dtype, device=dev)
    with torch.no_grad():
        base.weight.copy_(P["W0"])
    layer = LoRALinear(base, cfg.rank, cfg.alpha, cfg.init)
    layers, states = [layer], {}
    opt = build_lora_optimizer(cfg, layers)
    log = JsonlLogger(out_path, cfg)
    timer = StepTimer(dev)
    n = cfg.n_train
    bs = n if cfg.batch_size in (0, None) else cfg.batch_size
    dnorm = P["Delta"].norm()

    @torch.no_grad()
    def evaluate():
        return {"val_loss": mse(layer(P["Xva"]), P["Yva"]).item(),
                "train_loss_full": mse(layer(P["Xtr"]), P["Ytr"]).item(),
                "delta_err": ((layer.delta_weight() - P["Delta"]).norm() / dnorm).item()}

    log.log("eval", step=0, time=0.0, **evaluate())
    diverged, loss_val, val_hist = False, float("nan"), []
    for step in range(1, cfg.steps + 1):
        diag = cfg.diag_every > 0 and (step == 1 or step % cfg.diag_every == 0)
        if bs >= n:
            xb, yb = P["Xtr"], P["Ytr"]
        else:
            idx = torch.randint(0, n, (bs,), device=dev)
            xb, yb = P["Xtr"][idx], P["Ytr"][idx]
        timer.start()
        if diag:
            enable_full_grad(layers, True)
        loss = mse(layer(xb), yb)
        loss.backward()
        loss_val = loss.item()
        if diag:
            d = layer_diagnostics(layer, cfg.delta, cfg.lr_ratio)
            g_full, w_before = layer.weight.grad.clone(), layer.delta_weight()
            enable_full_grad(layers, False)
        if not math.isfinite(loss_val) or loss_val > 1e12:
            diverged = True
            timer.stop(count=False)
            break
        lora_update(cfg, layers, opt, states)
        timer.stop(count=not diag)
        if diag:
            log.log("diag", step=step, layer=0, **d, **step_alignment(layer, w_before, g_full))
        if step % cfg.log_every == 0 or step == 1:
            log.log("step", step=step, loss=loss_val, time=timer.total)
        if step % cfg.eval_every == 0 or step == cfg.steps:
            ev = evaluate()
            val_hist.append(ev["val_loss"])
            log.log("eval", step=step, time=timer.total, **ev)
    ev = evaluate()
    # Mean log10 validation loss over the whole run: rewards speed, so learning
    # rates that all end on the noise floor are not tied.
    ev["val_logauc"] = sum(math.log10(max(v, 1e-300)) for v in val_hist) / max(len(val_hist), 1)
    if not all(math.isfinite(v) for v in ev.values()):
        diverged = True
    final = {"val_loss": float("inf"), "delta_err": float("inf"), "val_logauc": float("inf")} if diverged else ev
    log.log("final", step=step, diverged=diverged, last_train_loss=loss_val,
            sec_per_step=timer.mean, peak_mem_mb=peak_memory_mb(dev), **final)
    log.close()
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--config-json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    d = json.loads(a.config_json) if a.config_json else yaml.safe_load(open(a.config))
    cfg = config_from_dict(d)
    if a.device:
        cfg.device = a.device
    print(run(cfg, a.out))

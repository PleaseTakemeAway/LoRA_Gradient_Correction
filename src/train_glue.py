"""GLUE fine-tuning of RoBERTa with LoRA on attention query/value.

    python -m src.train_glue --config configs/glue/smoke.yaml --out run.jsonl --device cuda

Splits: the official train set is split into train / val (val_size examples, fixed
split seed); LR is selected on val. The official validation set is used as the
test set and is only read at the end of a run.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import matthews_corrcoef

from .diagnostics import enable_full_grad, layer_diagnostics, step_alignment
from .lora import inject_lora
from .step import build_lora_optimizer, lora_update
from .utils import JsonlLogger, RunConfig, StepTimer, config_from_dict, peak_memory_mb, set_seed

TASKS = {  # name: (text keys, num_labels, metric)
    "rte": (("sentence1", "sentence2"), 2, "acc"),
    "mrpc": (("sentence1", "sentence2"), 2, "acc"),
    "cola": (("sentence", None), 2, "mcc"),
    "stsb": (("sentence1", "sentence2"), 1, "pearson"),
    "sst2": (("sentence", None), 2, "acc"),
    "qnli": (("question", "sentence"), 2, "acc"),
}
SPLIT_SEED = 1234


def load_data(cfg, tok):
    from datasets import load_dataset
    (k1, k2), _, _ = TASKS[cfg.task]
    ds = load_dataset("nyu-mll/glue", cfg.task)

    def enc(split):
        d = ds[split]
        e = tok(d[k1], d[k2] if k2 else None, truncation=True, max_length=cfg.max_len)
        return [(ids, lab) for ids, lab in zip(e["input_ids"], d["label"])]

    full = enc("train")
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(full))
    n_val = min(cfg.val_size, len(full) // 10)
    val = [full[i] for i in perm[:n_val]]
    train = [full[i] for i in perm[n_val:]]
    return train, val, enc("validation")


def collate(items, pad_id, device, regression):
    L = max(len(x) for x, _ in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    for i, (x, _) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x)
    y = torch.tensor([l for _, l in items], dtype=torch.float32 if regression else torch.long)
    return ids.to(device), (ids != pad_id).to(device), y.to(device)


def score(metric, pred, gold):
    if metric == "acc":
        return float((pred == gold).mean())
    if metric == "mcc":
        return float(matthews_corrcoef(gold, pred))
    return float(pearsonr(pred, gold)[0])


def run(cfg: RunConfig, out_path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(1)
    set_seed(cfg.seed)
    dev = cfg.device
    _, n_labels, metric = TASKS[cfg.task]
    regression = n_labels == 1
    tok = AutoTokenizer.from_pretrained(cfg.model)
    train, val, test = load_data(cfg, tok)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model, num_labels=n_labels).to(dev)
    layers = inject_lora(model, ("query", "value"), cfg.rank, cfg.alpha, cfg.init)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    for p in head:
        p.requires_grad_(True)
    states = {}
    opt = build_lora_optimizer(cfg, layers)
    opt_head = torch.optim.AdamW(head, lr=cfg.head_lr, weight_decay=0.0)
    warm = int(cfg.warmup_ratio * cfg.steps)
    sched_fn = lambda t: (t + 1) / max(warm, 1) if t < warm else max(0.0, (cfg.steps - t) / max(cfg.steps - warm, 1))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, sched_fn) for o in (opt, opt_head)]
    diag_layers = [layers[i] for i in cfg.diag_layers] if cfg.diag_every > 0 else []
    log = JsonlLogger(out_path, cfg)
    log.log("data", n_train=len(train), n_val=len(val), n_test=len(test), n_lora_layers=len(layers),
            n_lora_params=sum(l.A.numel() + l.B.numel() for l in layers), metric=metric)
    timer = StepTimer(dev)
    if str(dev).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.amp and str(dev).startswith("cuda"))

    def loss_fn(logits, y):
        logits = logits.float()
        return torch.nn.functional.mse_loss(logits.squeeze(-1), y) if regression \
            else torch.nn.functional.cross_entropy(logits, y)

    @torch.no_grad()
    def evaluate(data):
        model.eval()
        preds, golds, tot = [], [], 0.0
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
        for i in range(0, len(data), 256):
            ids, mask, y = collate([data[j] for j in order[i:i + 256]], tok.pad_token_id, dev, regression)
            with torch.autocast(**amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
            tot += loss_fn(logits, y).item() * len(y)
            preds.append((logits.float().squeeze(-1) if regression else logits.argmax(-1)).cpu().numpy())
            golds.append(y.cpu().numpy())
        model.train()
        return score(metric, np.concatenate(preds), np.concatenate(golds)), tot / len(data)

    rng = np.random.RandomState(cfg.seed)
    order, pos = rng.permutation(len(train)), 0
    model.train()
    diverged, loss_val = False, float("nan")
    for step in range(1, cfg.steps + 1):
        diag = cfg.diag_every > 0 and (step == 1 or step % cfg.diag_every == 0)
        timer.start()
        if diag:
            enable_full_grad(diag_layers, True)
        loss_val = 0.0
        for _ in range(cfg.grad_accum):          # gradients accumulate in .grad
            if pos + cfg.batch_size > len(order):
                order, pos = rng.permutation(len(train)), 0
            ids, mask, y = collate([train[j] for j in order[pos:pos + cfg.batch_size]], tok.pad_token_id, dev, regression)
            pos += cfg.batch_size
            with torch.autocast(**amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, y) / cfg.grad_accum
            loss.backward()
            loss_val += loss.item()
        if not math.isfinite(loss_val):
            diverged = True
            timer.stop(count=False)
            break
        if diag:
            pre = [(layer_diagnostics(l, cfg.delta, cfg.lr_ratio), l.weight.grad.clone(), l.delta_weight())
                   for l in diag_layers]
            enable_full_grad(diag_layers, False)
        lora_update(cfg, layers, opt, states)    # correction happens once, after accumulation
        opt_head.step()
        opt_head.zero_grad(set_to_none=True)
        for s in scheds:
            s.step()
        timer.stop(count=not diag)
        if diag:
            for li, l, (d, g_full, w_before) in zip(cfg.diag_layers, diag_layers, pre):
                log.log("diag", step=step, layer=li, **d, **step_alignment(l, w_before, g_full))
        if step % cfg.log_every == 0 or step == 1:
            log.log("step", step=step, loss=loss_val, time=timer.total, lr=scheds[0].get_last_lr()[0])
        if step % cfg.eval_every == 0 and step != cfg.steps:
            m, l = evaluate(val)
            log.log("eval", step=step, time=timer.total, val_metric=m, val_loss=l)
    if diverged:
        final = {"val_metric": float("nan"), "val_loss": float("inf"), "test_metric": float("nan")}
    else:
        m, l = evaluate(val)
        log.log("eval", step=step, time=timer.total, val_metric=m, val_loss=l)
        tm, tl = evaluate(test)                  # the only place the test set is read
        final = {"val_metric": m, "val_loss": l, "test_metric": tm, "test_loss": tl}
    log.log("final", step=step, diverged=diverged, last_train_loss=loss_val, metric=metric,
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

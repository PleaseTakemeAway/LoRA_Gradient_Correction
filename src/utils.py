"""Config, seeding, logging, timing, memory. Shared by every entry point."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

METHODS = ("vanilla", "lora_plus", "scaled_gd", "lora_pro", "lora_pro_x", "lora_pro_eqadam")


@dataclass
class RunConfig:
    # --- shared (the fields of plan section 4) ---
    entry: str = "toy"            # toy | glue
    task: str = "toy"             # toy, or a GLUE task name
    method: str = "vanilla"       # see METHODS
    rank: int = 8
    alpha: float = 8.0
    delta: float = 1e-6           # damping added to B^T B and A A^T
    lr: float = 1e-3
    lr_ratio: float = 1.0         # LR(B) / LR(A); lora_plus uses > 1
    optimizer: str = "sgd"        # sgd | adamw   (for the LoRA parameters)
    batch_size: int = 0           # 0 = full batch (toy only)
    steps: int = 1000
    seed: int = 0
    diag_every: int = 0           # 0 = no diagnostics
    # --- shared, secondary ---
    init: str = "b_zero"          # b_zero | both_small
    clip_norm: float = 0.0        # 0 = off. Applied after correction, before step.
    log_every: int = 10
    eval_every: int = 100
    device: str = "cpu"
    # --- toy ---
    d: int = 64
    r_star: int = 4
    sv_decay: float = 1.0         # sigma_1 / sigma_{r*} of Delta
    x_cond: float = 1.0           # condition number of the input covariance
    noise: float = 0.0            # std of label noise
    n_train: int = 4096
    n_val: int = 4096
    dtype: str = "float64"
    # --- glue ---
    model: str = "roberta-base"
    max_len: int = 256
    head_lr: float = 1e-3         # classifier head: always AdamW, never corrected
    warmup_ratio: float = 0.06
    grad_accum: int = 1
    amp: bool = True
    val_size: int = 1000          # held out from train for LR selection
    diag_layers: tuple = (0, 11, 23)   # indices into the list of LoRA layers

    def __post_init__(self):
        assert self.method in METHODS, self.method
        self.diag_layers = tuple(self.diag_layers)

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["diag_layers"] = list(self.diag_layers)
        return d

    def run_id(self) -> str:
        d = self.to_dict()
        d.pop("device")      # where it ran is not part of what was run
        blob = json.dumps(d, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def config_from_dict(d: dict) -> RunConfig:
    known = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = set(d) - known
    assert not unknown, f"unknown config fields: {sorted(unknown)}"
    return RunConfig(**d)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _clean(v):
    if isinstance(v, torch.Tensor):
        v = v.item()
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None   # strict JSON has no inf/nan
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


class JsonlLogger:
    """One JSON object per line. First line is the config; a run is complete iff
    it has a line with event == 'final'."""

    def __init__(self, path, cfg: RunConfig):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w")
        self.log("config", config=cfg.to_dict(), run_id=cfg.run_id(), seed=cfg.seed,
                 git=git_info(), torch=torch.__version__, host=os.uname().nodename,
                 started=time.strftime("%Y-%m-%dT%H:%M:%S"))

    def log(self, event, **kw):
        self.f.write(json.dumps({"event": event, **_clean(kw)}) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def read_run(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows


def is_complete(path) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        with open(p) as f:
            lines = f.read().strip().splitlines()
        return bool(lines) and json.loads(lines[-1]).get("event") == "final"
    except Exception:
        return False


class StepTimer:
    """Accumulates wall-clock over training steps only. Diagnostic and eval work
    happens outside start()/stop(), so it is excluded."""

    def __init__(self, device="cpu"):
        self.total = 0.0
        self.n = 0
        self.cuda = str(device).startswith("cuda")
        self._t = None

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def start(self):
        self._sync()
        self._t = time.perf_counter()

    def stop(self, count=True):
        self._sync()
        dt = time.perf_counter() - self._t
        if count:
            self.total += dt
            self.n += 1
        return dt

    @property
    def mean(self):
        return self.total / max(self.n, 1)


def peak_memory_mb(device="cpu") -> float:
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB -> MiB (Linux)

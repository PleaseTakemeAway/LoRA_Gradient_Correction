"""Two-stage sweep.

    python scripts/sweep.py configs/toy/base.yaml --stage 1 --workers 32
    python scripts/sweep.py configs/toy/base.yaml --stage 2 --workers 32
    python scripts/sweep.py configs/toy/base.yaml --stage all

Stage 1: one seed, every LR of every method.  Stage 2: for each (setting, method)
the LR with the best validation metric, several seeds.  Completed runs are skipped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils import config_from_dict, is_complete, read_run  # noqa: E402


def load_sweep(path):
    sw = yaml.safe_load(open(path))
    sw.setdefault("grid", {})
    sw.setdefault("stage1_seed", 0)
    sw.setdefault("stage2_seeds", [0, 1, 2])
    n_lr = {k: len(v["lr"]) for k, v in sw["methods"].items()}
    assert len(set(n_lr.values())) == 1, f"every method must get the same number of LR candidates: {n_lr}"
    return sw


def settings(sw):
    keys = list(sw["grid"])
    for vals in itertools.product(*[sw["grid"][k] for k in keys]):
        over = dict(zip(keys, vals))
        yield ",".join(f"{k}={v}" for k, v in over.items()) or "default", over


def make_row(sw, stage, sid, over, label, mover, lr, seed):
    d = {**sw["base"], **over, **{k: v for k, v in mover.items() if k != "lr"}}
    d.setdefault("method", label)
    if sw.get("alpha_equals_rank"):
        d["alpha"] = float(d["rank"])       # s = 1 at every rank
    if "task_steps" in sw:
        d["steps"] = sw["task_steps"][d["task"]]
    d.update(lr=float(lr), seed=seed, entry=sw["entry"])
    cfg = config_from_dict(d)
    return {"run_id": cfg.run_id(), "sweep": sw["name"], "stage": stage, "setting": sid,
            "label": label, "lr": float(lr), "seed": seed, "config": cfg.to_dict()}


def final_metric(run_path, metric):
    if not is_complete(run_path):
        return None
    return read_run(run_path)[-1].get(metric)


def manifest_stage1(sw):
    return [make_row(sw, 1, sid, over, label, mover, lr, sw["stage1_seed"])
            for sid, over in settings(sw) for label, mover in sw["methods"].items() for lr in mover["lr"]]


def select(sw, out):
    """Best LR per (setting, label) from the stage-1 validation metric."""
    metric, mode = sw["select"]["metric"], sw["select"]["mode"]
    sign = 1 if mode == "min" else -1
    sel = {}
    for row in manifest_stage1(sw):
        v = final_metric(out / "runs" / f"{row['run_id']}.jsonl", metric)
        key = f"{row['setting']}|{row['label']}"
        e = sel.setdefault(key, {"setting": row["setting"], "label": row["label"], "candidates": {}})
        e["candidates"][repr(row["lr"])] = v
    for e in sel.values():
        ok = {lr: v for lr, v in e["candidates"].items() if v is not None}
        assert ok, f"no finished non-diverged stage-1 run for {e['setting']} / {e['label']}"
        best = min(ok, key=lambda lr: sign * ok[lr])
        e["lr"], e["metric"] = float(best), ok[best]
        lrs = sorted(float(x) for x in e["candidates"])
        e["at_grid_edge"] = e["lr"] in (lrs[0], lrs[-1])
    json.dump(sel, open(out / "selection.json", "w"), indent=1)
    return sel


def manifest_stage2(sw, out):
    sel = select(sw, out)
    rows = []
    for sid, over in settings(sw):
        for label, mover in sw["methods"].items():
            for seed in sw["stage2_seeds"]:
                rows.append(make_row(sw, 2, sid, over, label, mover, sel[f"{sid}|{label}"]["lr"], seed))
    return rows


def execute(sw, rows, out, workers, gpus):
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not is_complete(out / "runs" / f"{r['run_id']}.jsonl")]
    todo = list({r["run_id"]: r for r in todo}.values())
    print(f"[{sw['name']}] {len(rows)} runs in manifest, {len(rows) - len(todo)} already complete, {len(todo)} to run")
    slots = queue.Queue()
    for i in range(workers):
        slots.put(gpus[i % len(gpus)] if gpus else None)

    def one(r):
        gpu = slots.get()
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        cfg = dict(r["config"])
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cfg["device"] = "cuda"
        # device is not part of the run identity
        cmd = [sys.executable, "-m", f"src.train_{sw['entry']}", "--config-json", json.dumps(r["config"]),
               "--device", cfg["device"], "--out", str(out / "runs" / f"{r['run_id']}.jsonl")]
        with open(out / "logs" / f"{r['run_id']}.log", "w") as lf:
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        slots.put(gpu)
        return r["run_id"], rc

    with ThreadPoolExecutor(workers) as ex:
        for i, (rid, rc) in enumerate(ex.map(one, todo), 1):
            if rc != 0:
                print(f"  FAILED {rid} (see logs/{rid}.log)")
            elif i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done", flush=True)
    missing = [r["run_id"] for r in rows if not is_complete(out / "runs" / f"{r['run_id']}.jsonl")]
    print(f"[{sw['name']}] complete {len(rows) - len(missing)}/{len(rows)}, missing {len(missing)}")
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--stage", default="all", choices=["1", "2", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", default="", help="comma separated GPU ids; empty = CPU")
    ap.add_argument("--dry", action="store_true", help="write the manifest, run nothing")
    a = ap.parse_args()
    sw = load_sweep(a.sweep)
    out = ROOT / "results" / sw["name"]
    out.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in a.gpus.split(",") if g]
    missing = []
    for stage in ([1, 2] if a.stage == "all" else [int(a.stage)]):
        rows = manifest_stage1(sw) if stage == 1 else manifest_stage2(sw, out)
        with open(out / f"manifest_stage{stage}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if not a.dry:
            missing += execute(sw, rows, out, a.workers, gpus)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()

"""Serial cost benchmark: step time and peak memory per method on one GPU, nothing
else running in this process. python scripts/bench_overhead.py [--task mrpc] [--steps 300]"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="mrpc"); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--out", default=str(ROOT / "results" / "overhead.md"))
a = ap.parse_args()
lines = ["| method | ms/step | vs vanilla | peak GPU MB |", "|---|---|---|---|"]
base = None
for m in ("vanilla", "lora_plus", "scaled_gd", "lora_pro", "lora_pro_x", "lora_pro_eqadam"):
    cfg = dict(entry="glue", task=a.task, method=m, optimizer="adamw", lr=1e-4, head_lr=5e-4, rank=8, alpha=8.0,
               batch_size=32, steps=a.steps, eval_every=10**9, log_every=100)
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as f:
        subprocess.check_call([sys.executable, "-m", "src.train_glue", "--config-json", json.dumps(cfg), "--out", f.name,
                               "--device", "cuda"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        fin = json.loads(open(f.name).read().strip().splitlines()[-1])
    ms = 1e3 * fin["sec_per_step"]
    base = base or ms
    lines.append(f"| {m} | {ms:.1f} | {ms / base:.2f}x | {fin['peak_mem_mb']:.0f} |")
    print(lines[-1], flush=True)
Path(a.out).write_text(f"Task {a.task}, RoBERTa-base, r=8, batch 32, {a.steps} steps, bf16, run one at a time.\n\n" + "\n".join(lines) + "\n")

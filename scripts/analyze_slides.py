"""Per-hypothesis numbers for the slides (RQ1, Analysis 1-3) from finished GLUE sweeps.

    python scripts/analyze_slides.py results/glue_main results/glue_rank

Only stage-2 runs (selected LR, 3 seeds) are used. Writes results/slides/slides.md and figures.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import is_complete, read_run  # noqa: E402

METHODS = ["vanilla", "lora_plus", "scaled_gd", "lora_pro", "lora_pro_eqadam"]
SAME_ITER = ["vanilla", "lora_plus", "scaled_gd", "lora_pro"]  # measured inside any run
LAYER_NAME = {0: "L0.query", 11: "L5.value", 23: "L11.value"}


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def pm(xs, scale=100.0, fmt="{:.1f}"):
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(np.mean(xs))} ± {fmt.format(np.std(xs, ddof=1))}"


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None

    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for u in np.unique(v):  # average ties
            r[v == u] = r[v == u].mean()
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def load(sweep_dirs):
    """-> {(task, rank, method, seed): summary dict}, list of missing run ids."""
    runs, missing = {}, []
    for d in sweep_dirs:
        d = Path(d)
        man = d / "manifest_stage2.jsonl"
        if not man.exists():
            print(f"[skip] {man} not found")
            continue
        for line in open(man):
            m = json.loads(line)
            p = d / "runs" / f"{m['run_id']}.jsonl"
            if not is_complete(p):
                missing.append(f"{d.name}/{m['run_id']}")
                continue
            rows = read_run(p)
            c, fin = m["config"], rows[-1]
            diag = [r for r in rows if r["event"] == "diag" and r["step"] > 1]  # step 1: B = 0
            s = {"test": fin.get("test_metric"), "val": fin.get("val_metric"), "lr": c["lr"],
                 "sec": fin.get("sec_per_step"), "diverged": fin.get("diverged")}
            for k in ["cos_step", "err_step", "erank_step", "rho_r", "rho_2r", "erank_g", "resid_irreducible",
                      *[f"cos_{x}" for x in SAME_ITER], *[f"err_{x}" for x in SAME_ITER]]:
                s[k] = mean([r.get(k) for r in diag])
                for L in LAYER_NAME:
                    s[f"{k}@{L}"] = mean([r.get(k) for r in diag if r["layer"] == L])
            runs[(c["task"], c["rank"], c["method"], c["seed"])] = s
    return runs, missing


def main(sweep_dirs):
    runs, missing = load(sweep_dirs)
    out = ROOT / "results" / "slides"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    settings = sorted({(t, r) for t, r, _, _ in runs})
    by = defaultdict(dict)  # (task, rank, method) -> {seed: s}
    for (t, r, m, sd), s in runs.items():
        by[(t, r, m)][sd] = s
    md = ["# Slide numbers (stage-2 runs: selected LR, test read once)", "",
          f"runs used: {len(runs)}, missing: {len(missing)} {missing if missing else ''}", ""]

    # ---- performance + RQ1
    md += ["## Performance (test, mean ± std over seeds, x100)", "",
           "| task | rank | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    gain = defaultdict(dict)  # (task, method) -> {rank: (mean gain, std)}
    for t, r in settings:
        cells = []
        for m in METHODS:
            ss = by.get((t, r, m), {})
            cells.append(pm([s["test"] for s in ss.values()]) + (f" (lr {next(iter(ss.values()))['lr']:g})" if ss else ""))
            base = by.get((t, r, "vanilla"), {})
            d = [ss[sd]["test"] - base[sd]["test"] for sd in ss if sd in base
                 and ss[sd]["test"] is not None and base[sd]["test"] is not None]
            if d and m != "vanilla":
                gain[(t, m)][r] = (100 * np.mean(d), 100 * np.std(d, ddof=1) if len(d) > 1 else 0.0)
        md.append(f"| {t} | {r} | " + " | ".join(cells) + " |")
    md += ["", "## RQ1: gain over vanilla (paired by seed, points) vs rank", "",
           "| task | method | " + " | ".join(f"r={r}" for r in sorted({r for _, r in settings})) + " |",
           "|---|---|" + "---|" * len({r for _, r in settings})]
    ranks_all = sorted({r for _, r in settings})
    for (t, m), g in sorted(gain.items()):
        md.append(f"| {t} | {m} | " + " | ".join(
            f"{g[r][0]:+.2f} ± {g[r][1]:.2f}" if r in g else "-" for r in ranks_all) + " |")
    tasks_multi = sorted({t for t, _ in settings if len({r for tt, r in settings if tt == t}) > 1})
    if tasks_multi:
        fig, axes = plt.subplots(1, len(tasks_multi), figsize=(4.5 * len(tasks_multi), 3.6), squeeze=False)
        for ax, t in zip(axes[0], tasks_multi):
            for m in METHODS[1:]:
                g = gain.get((t, m), {})
                rs = sorted(g)
                ax.errorbar(rs, [g[r][0] for r in rs], yerr=[g[r][1] for r in rs], marker="o", capsize=3, label=m)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("rank")
            ax.set_ylabel("test gain over vanilla (points)")
            ax.set_title(t)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figs" / "rq1_gain_vs_rank.png", dpi=150)
        plt.close(fig)

    # ---- Analysis 1
    md += ["", "## Analysis 1a: same-iterate alignment with the full gradient",
           "(measured on the iterates of vanilla runs, mean over diag steps > 1, seeds and 3 layers; "
           "E = ||G - G~||/||G||; raw E depends on the step scale, cos does not)", "",
           "| task | rank | " + " | ".join(f"cos {m}" for m in SAME_ITER) + " | "
           + " | ".join(f"E {m}" for m in SAME_ITER) + " | irreducible |",
           "|---|---|" + "---|" * (2 * len(SAME_ITER) + 1)]
    for t, r in settings:
        ss = list(by.get((t, r, "vanilla"), {}).values())
        if not ss:
            continue
        md.append(f"| {t} | {r} | " + " | ".join(f3(mean([s[f'cos_{m}'] for s in ss])) for m in SAME_ITER) + " | "
                  + " | ".join(f3(mean([s[f'err_{m}'] for s in ss])) for m in SAME_ITER)
                  + f" | {f3(mean([s['resid_irreducible'] for s in ss]))} |")
    md += ["", "## Analysis 1b: alignment of the actual update dW after the optimizer step (each method's own run)", "",
           "| task | rank | " + " | ".join(f"cos {m}" for m in METHODS) + " | " + " | ".join(f"E {m}" for m in METHODS) + " |",
           "|---|---|" + "---|" * (2 * len(METHODS))]
    for t, r in settings:
        md.append(f"| {t} | {r} | "
                  + " | ".join(f3(mean([s["cos_step"] for s in by.get((t, r, m), {}).values()])) for m in METHODS) + " | "
                  + " | ".join(f3(mean([s["err_step"] for s in by.get((t, r, m), {}).values()])) for m in METHODS) + " |")

    # ---- Analysis 2
    md += ["", "## Analysis 2: spectrum of the full gradient (vanilla runs)", "",
           "| task | rank | layer | rho_r | rho_2r | erank | irreducible resid |", "|---|---|---|---|---|---|---|"]
    for t, r in settings:
        ss = list(by.get((t, r, "vanilla"), {}).values())
        for L, name in LAYER_NAME.items():
            if ss:
                md.append(f"| {t} | {r} | {name} | " + " | ".join(
                    f3(mean([s[f"{k}@{L}"] for s in ss])) for k in ["rho_r", "rho_2r"])
                    + f" | {mean([s[f'erank_g@{L}'] for s in ss]):.1f} | {f3(mean([s[f'resid_irreducible@{L}'] for s in ss]))} |")

    # ---- Analysis 3
    pts = []  # (task, rank, seed, method, dP, dE_same, dcos_same, dE_step, dcos_step)
    for (t, r, m, sd), s in runs.items():
        b = runs.get((t, r, "vanilla", sd))
        if m == "vanilla" or b is None or s["test"] is None or b["test"] is None:
            continue
        key = "lora_pro" if m == "lora_pro_eqadam" else m
        sub = lambda a, c: None if a is None or c is None else a - c
        pts.append(dict(task=t, rank=r, seed=sd, method=m, dP=100 * (s["test"] - b["test"]),
                        dE_same=sub(b["err_vanilla"], b[f"err_{key}"]), dcos_same=sub(b[f"cos_{key}"], b["cos_vanilla"]),
                        dE_step=sub(b["err_step"], s["err_step"]), dcos_step=sub(s["cos_step"], b["cos_step"])))
    md += ["", "## Analysis 3: dP vs dE over (task, rank, seed)",
           "dP = test(method) - test(vanilla), same seed, points. dE_same / dcos_same: same-iterate alignment gain on the "
           "vanilla run (eqadam uses the lora_pro direction). dE_step / dcos_step: post-step alignment, method run minus vanilla run.", "",
           "| subset | n | Spearman dE_same | dcos_same | dE_step | dcos_step |", "|---|---|---|---|---|---|"]
    xs = ["dE_same", "dcos_same", "dE_step", "dcos_step"]

    def row(name, sel):
        cells = []
        for x in xs:
            q = [p for p in sel if p[x] is not None]
            rho = spearman([p[x] for p in q], [p["dP"] for p in q])
            cells.append("-" if rho is None else f"{rho:+.2f}")
        md.append(f"| {name} | {len(sel)} | " + " | ".join(cells) + " |")

    row("all", pts)
    for m in METHODS[1:]:
        row(m, [p for p in pts if p["method"] == m])
    for t in sorted({p["task"] for p in pts}):
        row(f"task={t}", [p for p in pts if p["task"] == t])
    if pts:
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
        marks = dict(zip(sorted({p["task"] for p in pts}), "osD^v<"))
        for ax, x in zip(axes, xs):
            for i, m in enumerate(METHODS[1:]):
                for t, mk in marks.items():
                    q = [p for p in pts if p["method"] == m and p["task"] == t and p[x] is not None]
                    ax.scatter([p[x] for p in q], [p["dP"] for p in q], marker=mk, color=f"C{i}", s=22, alpha=0.8,
                               label=f"{m}" if t == list(marks)[0] else None)
            ax.axhline(0, color="k", lw=0.6)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_xlabel(x)
            ax.set_ylabel("dP (points)")
        axes[0].legend(fontsize=7)
        fig.suptitle("markers: " + ", ".join(f"{mk}={t}" for t, mk in marks.items()), fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "figs" / "analysis3_dP_vs_dE.png", dpi=150)
        plt.close(fig)
    json.dump(pts, open(out / "analysis3_points.json", "w"), indent=1)

    # ---- cost
    md += ["", "## Cost in the sweep (sec/step under shared GPUs, mean over runs)", "",
           "| method | sec/step | ratio to vanilla |", "|---|---|---|"]
    sec = {m: mean([s["sec"] for (_, _, mm, _), s in runs.items() if mm == m]) for m in METHODS}
    for m in METHODS:
        if sec[m] and sec["vanilla"]:
            md.append(f"| {m} | {sec[m]:.4f} | {sec[m] / sec['vanilla']:.2f} |")
    (out / "slides.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/glue_main", "results/glue_rank"])

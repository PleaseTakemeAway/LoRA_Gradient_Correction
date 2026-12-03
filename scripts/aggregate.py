"""JSONL runs -> summary table (markdown + json) and figures.

    python scripts/aggregate.py results/toy_base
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
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils import is_complete, read_run  # noqa: E402

DIAG_KEYS = ["cos_vanilla", "cos_lora_plus", "cos_scaled_gd", "cos_lora_pro",
             "cos_step", "err_step", "resid_irreducible", "rho_r",
             "rho_2r", "erank_g", "kappa_BtB", "normA_over_normB"]
LOG_DIAG = {"kappa_BtB", "kappa_AAt", "normA_over_normB"}


def load_manifest(out, stage):
    p = out / f"manifest_stage{stage}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def ms(vals, fmt="{:.3g}"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return f"{fmt.format(np.mean(vals))} ± {fmt.format(np.std(vals, ddof=1))}"


def steps_to_tol(rows, key, tol, mode):
    for r in rows:
        if r["event"] == "eval" and r.get(key) is not None:
            if (mode == "min" and r[key] <= tol) or (mode == "max" and r[key] >= tol):
                return r["step"]
    return None


def series(rows, event, key, x="step"):
    pts = [(r[x], r[key]) for r in rows if r["event"] == event and r.get(key) is not None and r.get(x) is not None]
    return np.array(pts, dtype=float).reshape(-1, 2)


def mean_curve(curves):
    curves = [c for c in curves if len(c)]
    if not curves:
        return None, None
    n = min(len(c) for c in curves)
    return curves[0][:n, 0], np.mean([c[:n, 1] for c in curves], axis=0)


def main(out):
    out = Path(out)
    sw = yaml.safe_load(open(next(p for p in (ROOT / "configs").glob("*/*.yaml") if (yaml.safe_load(open(p)) or {}).get("name") == out.name))) \
        if len(sys.argv) < 3 else yaml.safe_load(open(sys.argv[2]))
    metric, mode = sw["select"]["metric"], sw["select"]["mode"]
    curve = sw.get("curve", {"key": metric, "log": False})
    report = sw.get("report", [])
    runs = {}
    for stage in (1, 2):
        for r in load_manifest(out, stage):
            p = out / "runs" / f"{r['run_id']}.jsonl"
            r["rows"] = read_run(p) if is_complete(p) else None
            runs[(stage, r["run_id"])] = r
    s1 = [r for (st, _), r in runs.items() if st == 1]
    s2 = [r for (st, _), r in runs.items() if st == 2]
    n_missing = sum(r["rows"] is None for r in runs.values())
    sel = json.load(open(out / "selection.json")) if (out / "selection.json").exists() else {}
    labels = list(sw["methods"])
    setting_ids = list(dict.fromkeys(r["setting"] for r in s1))
    L = [f"# {sw['name']}", "", f"runs in manifest: {len(runs)}, missing: {n_missing}", ""]
    summary = {"sweep": sw["name"], "missing": n_missing, "settings": {}}

    # ---- stage 2 table ----
    L += [f"## Stage 2: best LR, seeds {sw.get('stage2_seeds')}", "",
          "LR chosen on stage-1 `%s` (%s). `edge` = chosen LR is at the border of its grid." % (metric, mode), ""]
    cols = ["setting", "method", "lr", metric] + report
    if "tol" in curve:
        cols.append(f"steps to {curve['key']}<={curve['tol']}" if curve.get("mode", "min") == "min"
                    else f"steps to {curve['key']}>={curve['tol']}")
    cols += ["ms/step", "peak MB", "diverged"]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for sid in setting_ids:
        summary["settings"][sid] = {}
        for lab in labels:
            rs = [r for r in s2 if r["setting"] == sid and r["label"] == lab and r["rows"]]
            if not rs:
                continue
            fin = [r["rows"][-1] for r in rs]
            e = sel.get(f"{sid}|{lab}", {})
            row = [sid, lab, f"{rs[0]['lr']:g}" + (" (edge)" if e.get("at_grid_edge") else ""),
                   ms([f.get(metric) for f in fin])]
            row += [ms([f.get(k) for f in fin]) for k in report]
            if "tol" in curve:
                st = [steps_to_tol(r["rows"], curve["key"], curve["tol"], curve.get("mode", "min")) for r in rs]
                row.append(ms(st, "{:.0f}") + (f" ({sum(s is None for s in st)} never)" if None in st else ""))
            row += [ms([1e3 * f["sec_per_step"] for f in fin], "{:.2f}"), ms([f["peak_mem_mb"] for f in fin], "{:.0f}"),
                    str(sum(bool(f.get("diverged")) for f in fin))]
            L.append("| " + " | ".join(row) + " |")
            summary["settings"][sid][lab] = {
                "lr": rs[0]["lr"], "n": len(rs), "at_grid_edge": e.get("at_grid_edge"),
                **{k: [f.get(k) for f in fin] for k in [metric, *report, "sec_per_step", "peak_mem_mb"]}}
    # ---- stage 1 table ----
    L += ["", f"## Stage 1: LR sensitivity (seed {sw.get('stage1_seed', 0)}, `{metric}`; `div` = diverged)", ""]
    for sid in setting_ids:
        L += [f"**{sid}**", "", "| method | " + " | ".join(f"lr#{i+1}" for i in range(len(sw['methods'][labels[0]]['lr']))) + " |",
              "|" + "---|" * (1 + len(sw["methods"][labels[0]]["lr"]))]
        for lab in labels:
            rs = sorted([r for r in s1 if r["setting"] == sid and r["label"] == lab], key=lambda r: r["lr"])
            cells = []
            for r in rs:
                v = r["rows"][-1].get(metric) if r["rows"] else None
                cells.append(f"{r['lr']:g}: " + ("missing" if r["rows"] is None else "div" if v is None else f"{v:.3g}"))
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    # ---- figures ----
    figdir = out / "figs"
    figdir.mkdir(exist_ok=True)
    cmap = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20")
    color = {lab: cmap(i) for i, lab in enumerate(labels)}
    for xkey, fname in (("step", "curves_step.png"), ("time", "curves_time.png")):
        ncol = min(3, len(setting_ids))
        nrow = -(-len(setting_ids) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.5 * nrow), squeeze=False)
        for ax in axes.flat[len(setting_ids):]:
            ax.axis("off")
        for ax, sid in zip(axes.flat, setting_ids):
            for lab in labels:
                rs = [r for r in s2 if r["setting"] == sid and r["label"] == lab and r["rows"]]
                x, y = mean_curve([series(r["rows"], "eval", curve["key"], xkey) for r in rs])
                if x is not None:
                    ax.plot(x, y, label=lab, color=color[lab], lw=1.5)
            ax.set_title(sid, fontsize=9)
            ax.set_xlabel("step" if xkey == "step" else "train wall-clock (s), diagnostics excluded")
            ax.set_ylabel(curve["key"])
            if curve.get("log"):
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figdir / fname, dpi=130); plt.close(fig)
    for sid in setting_ids:
        have = [r for r in s2 if r["setting"] == sid and r["rows"] and any(x["event"] == "diag" for x in r["rows"])]
        if not have:
            continue
        fig, axes = plt.subplots(3, 4, figsize=(17, 9.5))
        for ax, key in zip(axes.flat, DIAG_KEYS):
            for lab in labels:
                per_run = []
                for r in have:
                    if r["label"] != lab:
                        continue
                    acc = defaultdict(list)       # average over diagnosed layers
                    for x in r["rows"]:
                        if x["event"] == "diag" and x.get(key) is not None:
                            acc[x["step"]].append(x[key])
                    per_run.append(np.array([(s, np.mean(v)) for s, v in sorted(acc.items())]).reshape(-1, 2))
                x, y = mean_curve(per_run)
                if x is not None:
                    ax.plot(x, y, label=lab, color=color[lab], lw=1.3)
            ax.set_title(key + "  (line = method being trained)", fontsize=9)
            ax.set_xlabel("step"); ax.grid(alpha=0.3)
            if key in LOG_DIAG:
                ax.set_yscale("log")
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"{sw['name']}: {sid}", fontsize=10)
        fig.tight_layout(); fig.savefig(figdir / f"diag_{sid.replace('=', '').replace(',', '_')}.png", dpi=110); plt.close(fig)
    print("\n".join(L[:4]))
    print(f"wrote {out/'summary.md'} and {figdir}/")


if __name__ == "__main__":
    main(sys.argv[1])

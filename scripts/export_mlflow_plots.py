"""Plot training/validation curves of every 'final' MLflow run and dump a CSV summary of all runs.
    python scripts/export_mlflow_plots.py <mlflow.db> <out_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient

db, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
mlflow.set_tracking_uri("sqlite:///" + os.path.abspath(db).replace("\\", "/"))
cl = MlflowClient()
rows = []
for exp in cl.search_experiments():
    runs = cl.search_runs([exp.experiment_id], max_results=1000)
    for r in runs:
        rows.append({"experiment": exp.name, "run": r.info.run_name, "stage": r.data.tags.get("stage", ""), **{f"param.{k}": v for k, v in r.data.params.items()},
                     **{f"metric.{k}": v for k, v in r.data.metrics.items()}})
        if r.data.tags.get("stage") != "final":
            continue
        hist = {k: cl.get_metric_history(r.info.run_id, k) for k in r.data.metrics}
        hist = {k: v for k, v in hist.items() if len(v) > 2}  # per-epoch curves only
        if not hist:
            continue
        groups = {}
        for k in hist:
            g = "psnr (dB)" if "psnr" in k else ("loss" if any(s in k for s in ("loss", "train_ce", "g_", "d_", "bal")) else ("weights" if k.startswith("wbar") else "validation"))
            groups.setdefault(g, []).append(k)
        fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.4), squeeze=False)
        for ax, (g, ks) in zip(axes[0], groups.items()):
            for k in ks:
                ax.plot([m.step for m in hist[k]], [m.value for m in hist[k]], label=k)
            ax.set_title(f"{exp.name} / {r.info.run_name}: {g}", fontsize=8); ax.set_xlabel("epoch"); ax.legend(fontsize=6); ax.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(out, f"curves_{exp.name}_{r.info.run_name}.png"), dpi=140); plt.close(fig)

import csv
keys = sorted({k for r in rows for k in r})
with open(os.path.join(out, "all_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
print("runs:", len(rows), "->", out)

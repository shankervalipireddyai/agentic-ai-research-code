#!/usr/bin/env python
"""Paper 21, step 3: figures from the real result CSVs (no hand-entered data)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RES, FIG = BASE / "results", BASE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

mr = pd.read_csv(RES / "model_results.csv")

# Fig 1: HDFS F1 by feature set (LogReg, both splits)
h = mr[(mr.task == "hdfs_block") & (mr.model == "LogReg")]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
x = range(3)
for i, split in enumerate(["stratified", "temporal"]):
    vals = [h[(h.split == split) & (h.features == f)].f1.iloc[0] for f in ["VOL", "COUNT", "OBS"]]
    ax.bar([v + (i - 0.5) * 0.38 for v in x], vals, width=0.38, label=split)
ax.set_xticks(list(x)); ax.set_xticklabels(["Volume only", "Template counts", "+ Observability"])
ax.set_ylabel("F1 (HDFS block anomaly, LogReg)"); ax.set_ylim(0, 1.05); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "fig1_hdfs_f1.pdf"); plt.close(fig)

# Fig 2: BGL F1 detect vs forecast
b = mr[mr.task.str.startswith("bgl")]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for i, task in enumerate(["bgl_detect", "bgl_forecast"]):
    vals = [b[(b.task == task) & (b.features == f)].f1.iloc[0] for f in ["VOL", "COUNT", "OBS"]]
    ax.bar([v + (i - 0.5) * 0.38 for v in x], vals, width=0.38,
           label="same-hour detection" if i == 0 else "next-hour forecast")
ax.set_xticks(list(x)); ax.set_xticklabels(["Volume only", "Template counts", "+ Observability"])
ax.set_ylabel("F1 (BGL hourly windows, LogReg)"); ax.set_ylim(0, 0.5); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "fig2_bgl_f1.pdf"); plt.close(fig)

# Fig 3: HDFS drift across chunks
d = pd.read_csv(RES / "hdfs_drift_chunks.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(d.chunk, d.js_divergence_vs_ref, marker="o", ms=3, label="JS divergence vs first chunk")
ax.plot(d.chunk, d.error_template_frac, marker="s", ms=3, label="error-template fraction")
ax.set_xlabel("Chronological chunk (of 20)"); ax.set_ylabel("rate / divergence"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "fig3_hdfs_drift.pdf"); plt.close(fig)

# Fig 4: BGL daily alert rate and unseen fraction
g = pd.read_csv(RES / "bgl_daily_drift.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
ax.plot(g.day, g.alert_rate, lw=1, label="alert rate")
ax.plot(g.day, g.unseen_frac, lw=1, label="unseen-template fraction")
ax.set_xlabel("Day (from 2005-06-03)"); ax.set_ylabel("rate"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "fig4_bgl_daily.pdf"); plt.close(fig)
print("figures written:", sorted(p.name for p in FIG.glob('*.pdf')))

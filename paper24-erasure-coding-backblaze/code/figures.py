#!/usr/bin/env python3
"""Paper 24 figures, all plotted from results/*.csv produced by real runs."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

def read(name):
    with open(os.path.join(RES, name)) as fh:
        return list(csv.DictReader(fh))

# Fig 1: AFR by model (models with >=1M drive-days), with 95% CI
models = [m for m in read("afr_by_model.csv") if int(m["drive_days"]) >= 1_000_000]
models.sort(key=lambda m: float(m["afr_pct"]))
labels = [m["model"][:28] for m in models]
afr = np.array([float(m["afr_pct"]) for m in models])
lo = afr - np.array([float(m["afr_lo95"]) for m in models])
hi = np.array([float(m["afr_hi95"]) for m in models]) - afr
fig, ax = plt.subplots(figsize=(8, max(4, 0.42 * len(models))))
ax.barh(labels, afr, xerr=[lo, hi], capsize=2, color="#4477aa")
ax.set_xlabel("Annualised failure rate (%) — empirical, Backblaze Q1+Q2 2026")
ax.set_title("Fig. 1  AFR by drive model (≥1M drive-days), 95% Poisson CI")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_afr_by_model.pdf")); plt.close(fig)

# Fig 2: AFR by power-on age bin
ages = read("afr_by_age.csv")
x = [a["age_bin_years"] for a in ages]; y = [float(a["afr_pct"]) for a in ages]
ylo = [float(a["afr_pct"]) - float(a["afr_lo95"]) for a in ages]
yhi = [float(a["afr_hi95"]) - float(a["afr_pct"]) for a in ages]
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x, y, yerr=[ylo, yhi], capsize=3, color="#cc6677")
ax.set_xlabel("Drive age bin (years, from SMART 9 power-on hours)")
ax.set_ylabel("AFR (%)")
ax.set_title("Fig. 2  Empirical AFR by drive age")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_afr_by_age.pdf")); plt.close(fig)

# Fig 3: durability nines by scheme x scenario at 200 MB/s
grid = [g for g in read("durability_grid.csv") if g["rebuild_bw_mbs"] == "200"]
scen_order = ["fleet_mean_empirical", "model_median_big", "model_p75_big",
              "model_p90_big", "worst_big_model", "paper11_assumed_1.57"]
schemes = []
for g in grid:
    if g["scheme"] not in schemes: schemes.append(g["scheme"])
fig, ax = plt.subplots(figsize=(9, 4.5))
xs = np.arange(len(schemes)); width = 0.13
for i, s in enumerate(scen_order):
    vals = []
    for sch in schemes:
        row = [g for g in grid if g["scenario"] == s and g["scheme"] == sch][0]
        v = row["nines"]; vals.append(16.0 if v.startswith(">") else float(v))
    ax.bar(xs + i * width, vals, width, label=s)
ax.set_xticks(xs + width * 2.5); ax.set_xticklabels(schemes, rotation=20)
ax.set_ylabel("Durability (nines, per stripe per year, model)")
ax.set_title("Fig. 3  Model durability by scheme and empirical AFR scenario (200 MB/s rebuild)")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_durability_scenarios.pdf")); plt.close(fig)

# Fig 4: rebuild traffic vs storage overhead (fleet-mean scenario, 200 MB/s)
rows = [g for g in grid if g["scenario"] == "fleet_mean_empirical"]
fig, ax = plt.subplots(figsize=(7, 4.5))
for g in rows:
    ax.scatter(float(g["storage_overhead"]), float(g["rebuild_traffic_tb_per_usable_pb_year"]), s=70)
    ax.annotate(g["scheme"], (float(g["storage_overhead"]), float(g["rebuild_traffic_tb_per_usable_pb_year"])),
                textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("Storage overhead (n/k)")
ax.set_ylabel("Rebuild traffic (TB read per usable PB per year, model)")
ax.set_title("Fig. 4  Overhead vs. rebuild traffic at empirical fleet-mean AFR")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_overhead_traffic.pdf")); plt.close(fig)
print("figures written:", sorted(os.listdir(FIG)))

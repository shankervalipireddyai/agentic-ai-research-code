#!/usr/bin/env python3
"""Paper 23 figures, generated only from results/*.csv."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R="results"; F="figures"
dh=pd.read_csv(f"{R}/duration_hist.csv"); sh=pd.read_csv(f"{R}/size_hist.csv")
tc=pd.read_csv(f"{R}/tiering_costs.csv"); ck=pd.read_csv(f"{R}/checkpoint_waste.csv")

plt.figure(figsize=(6,3.6))
plt.bar(range(len(dh)), dh["count"], width=1.0)
plt.xticks(range(0,len(dh),4), [f"{dh.bin_left_s[i]:.0f}" for i in range(0,len(dh),4)])
plt.xlabel("task duration bin left edge (s, log-spaced bins)"); plt.ylabel("tasks")
plt.title("Fig. 1  Task duration distribution (real trace, valid rows)")
plt.tight_layout(); plt.savefig(f"{F}/fig1_duration.pdf"); plt.close()

plt.figure(figsize=(6,3.6))
plt.bar(range(len(sh)), sh["count"], width=1.0, color="darkgreen")
plt.xticks(range(0,len(sh),3), [f"{sh.bin_left_mmu[i]:.3g}" for i in range(0,len(sh),3)])
plt.xlabel("footprint proxy bin left edge (plan_mem x instance_num, machine-memory units)")
plt.ylabel("tasks"); plt.title("Fig. 2  Task footprint-proxy distribution (real trace)")
plt.tight_layout(); plt.savefig(f"{F}/fig2_size.pdf"); plt.close()

piv=tc.pivot(index="retention", columns="policy", values="relative_total_cost")
piv=piv.reindex(["1h","24h","7d"])
plt.figure(figsize=(6,3.6))
piv.plot(kind="bar", ax=plt.gca())
plt.ylabel("modelled total cost (all-hot = 1.0)"); plt.xlabel("retention window (model parameter)")
plt.title("Fig. 3  Modelled tiering cost by policy and retention")
plt.tight_layout(); plt.savefig(f"{F}/fig3_tiering.pdf"); plt.close()

plt.figure(figsize=(6,3.6))
x=range(len(ck))
for col,lab in [("waste_fixed_60","fixed 60s"),("waste_fixed_300","fixed 300s"),
                ("waste_fixed_900","fixed 900s"),("waste_fixed_3600","fixed 3600s"),
                ("waste_young_daly","Young/Daly per class")]:
    plt.plot(x, ck[col]*100, marker="o", label=lab)
plt.xticks(x, ck["duration_class"]); plt.ylabel("modelled waste (% of wall time)")
plt.xlabel("task duration class"); plt.title("Fig. 4  Modelled checkpoint waste by interval policy")
plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{F}/fig4_checkpoint.pdf"); plt.close()
print("figures done")

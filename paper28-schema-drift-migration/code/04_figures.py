"""Figures from real result CSVs + combined numbers.json."""
import json, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE = os.path.join(os.path.dirname(__file__), "..")
p = pd.read_csv(os.path.join(BASE, "results", "drift_pairs.csv"))
s = pd.read_csv(os.path.join(BASE, "results", "socrata_schemas.csv"))
a = pd.read_csv(os.path.join(BASE, "results", "airflow_dag_changes.csv"))
sn = json.load(open(os.path.join(BASE, "results", "socrata_numbers.json")))
af = json.load(open(os.path.join(BASE, "results", "airflow_summary.json")))
# Fig1 change-type totals
tot = {c: int(p[c].sum()) for c in ["added", "removed", "renamed", "type_changed"]}
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(list(tot.keys()), list(tot.values())); ax.set_ylabel("changes across 77 edition pairs")
ax.set_title("Fig. 1  Real schema changes by type (Socrata families)")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figures", "fig1_change_types.pdf")); plt.close()
# Fig2 distribution of changes per pair (shows zero-drift mass)
fig, ax = plt.subplots(figsize=(5, 3))
ax.hist(p["total_changes"], bins=[0, 1, 5, 10, 20, 50, 100, 600]); ax.set_xlabel("total changes per edition pair"); ax.set_ylabel("pairs")
ax.set_title("Fig. 2  Drift per pair: most pairs change nothing")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figures", "fig2_drift_hist.pdf")); plt.close()
# Fig3 schema size distribution
fig, ax = plt.subplots(figsize=(5, 3))
ax.hist(s["n_columns"], bins=25); ax.set_xlabel("columns per dataset schema"); ax.set_ylabel("datasets")
ax.set_title("Fig. 3  Schema sizes, 700 real Socrata datasets")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figures", "fig3_schema_sizes.pdf")); plt.close()
# Fig4 Airflow file-change status in sample
fig, ax = plt.subplots(figsize=(5, 3))
vc = a["status"].value_counts()
ax.bar(vc.index, vc.values); ax.set_ylabel("file-change records (40-commit sample)")
ax.set_title("Fig. 4  Airflow example-DAG file changes by status")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figures", "fig4_airflow_status.pdf")); plt.close()
# Fig5 effort vs changes scatter
fig, ax = plt.subplots(figsize=(5, 3))
ax.scatter(p["total_changes"], p["effort_points"], s=12); ax.set_xlabel("total changes"); ax.set_ylabel("effort points (model)")
ax.set_title("Fig. 5  Migration-effort model vs. observed changes")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "figures", "fig5_effort.pdf")); plt.close()
combined = {"socrata": sn, "airflow": af,
  "airflow_status_counts_sample": {k: int(v) for k, v in a["status"].value_counts().items()},
  "scale_target": ">=500 Socrata snapshots OR >=1000 DAG versions",
  "scale_met": "700 Socrata snapshots (target met on Socrata arm); Airflow arm is commit-level (397 commits, 40 sampled for file detail) and does not claim 1000 versions"}
json.dump(combined, open(os.path.join(BASE, "results", "numbers.json"), "w"), indent=2)
print(json.dumps(combined, indent=2))

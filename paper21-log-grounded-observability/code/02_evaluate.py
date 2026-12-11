#!/usr/bin/env python
"""Paper 21, step 2: observability evaluation on the parsed real logs.

Pre-registered headline question (fixed before any model was run):
  Do observability signals derived from parsed logs (template coverage,
  unseen-template rate, template entropy, error-template fraction, template
  rarity) improve failure detection over (a) volume alone and (b) raw
  template counts, on real labelled data?

HDFS: per-block anomaly detection (LogHub labels), stratified + temporal
splits, LogisticRegression and IsolationForest, feature sets VOL / COUNT / OBS.
BGL: hourly windows — same-window alert detection and next-hour alert
forecasting, LogisticRegression, feature sets VOL / COUNT / OBS.
All metrics are computed from the CSVs written by 01_parse_features.py.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
rng = 21
out_rows = []
numbers = {}

def metrics(y, pred, score):
    return dict(
        precision=round(float(precision_score(y, pred, zero_division=0)), 4),
        recall=round(float(recall_score(y, pred, zero_division=0)), 4),
        f1=round(float(f1_score(y, pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y, score)), 4),
        pr_auc=round(float(average_precision_score(y, score)), 4))

# ------------------------------------------------------------------ HDFS
df = pd.read_csv(RES / "hdfs_block_features.csv")
cnt_cols = [c for c in df.columns if c.startswith("cnt_")]
obs_cols = ["distinct_ratio", "template_entropy", "error_frac", "unseen_frac",
            "log_min_template_share"]
FEATS = {"VOL": ["n_events"], "COUNT": cnt_cols, "OBS": cnt_cols + obs_cols}
y_all = df["label"].values

def run_hdfs(split_name, tr_idx, te_idx):
    for fs_name, cols in FEATS.items():
        Xtr = df.iloc[tr_idx][cols].values.astype(float)
        Xte = df.iloc[te_idx][cols].values.astype(float)
        ytr, yte = y_all[tr_idx], y_all[te_idx]
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(sc.transform(Xtr), ytr)
        p = lr.predict(sc.transform(Xte)); s = lr.predict_proba(sc.transform(Xte))[:, 1]
        m = metrics(yte, p, s)
        out_rows.append(dict(task="hdfs_block", split=split_name, model="LogReg",
                             features=fs_name, n_train=len(tr_idx), n_test=len(te_idx), **m))
        numbers[f"hdfs_{split_name}_logreg_{fs_name.lower()}"] = m
        iso = IsolationForest(n_estimators=100, contamination="auto",
                              random_state=rng, n_jobs=4)
        iso.fit(Xtr)
        s_iso = -iso.score_samples(Xte)
        p_iso = (iso.predict(Xte) == -1).astype(int)
        m2 = metrics(yte, p_iso, s_iso)
        out_rows.append(dict(task="hdfs_block", split=split_name, model="IsoForest",
                             features=fs_name, n_train=len(tr_idx), n_test=len(te_idx), **m2))
        numbers[f"hdfs_{split_name}_isoforest_{fs_name.lower()}"] = m2

idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.30, random_state=rng, stratify=y_all)
run_hdfs("stratified", tr, te)
cut = int(0.70 * len(df))
order = np.argsort(df["order"].values)
run_hdfs("temporal", order[:cut], order[cut:])

# single-signal analysis: unseen-template presence vs anomaly (test, stratified)
te_df = df.iloc[te]
for sig in ["unseen_frac", "error_frac", "template_entropy"]:
    auc = roc_auc_score(te_df["label"], te_df[sig])
    numbers[f"hdfs_single_signal_auc_{sig}"] = round(float(auc), 4)
flag = (te_df["unseen_frac"] > 0).astype(int)
numbers["hdfs_unseen_flag"] = metrics(te_df["label"], flag, te_df["unseen_frac"])
numbers["hdfs_anomaly_rate_test"] = round(float(te_df["label"].mean()), 4)
numbers["hdfs_blocks_total"] = int(len(df))
numbers["hdfs_anomalies_total"] = int(y_all.sum())

# ------------------------------------------------------------------ BGL
bgl = pd.read_csv(RES / "bgl_hourly_windows.csv")
frac_cols = [c for c in bgl.columns if c.startswith("frac_")]
BFEATS = {"VOL": ["lines"],
          "COUNT": frac_cols,
          "OBS": frac_cols + ["distinct_templates", "template_entropy", "unseen_frac"]}
bgl = bgl.sort_values("hour").reset_index(drop=True)
for task_name, y in [("detect", bgl["has_alert"].values),
                     ("forecast", np.roll(bgl["has_alert"].values, -1)[:-1])]:
    d = bgl.iloc[:-1] if task_name == "forecast" else bgl
    cut = int(0.70 * len(d))
    for fs_name, cols in BFEATS.items():
        Xtr, Xte = d.iloc[:cut][cols].values.astype(float), d.iloc[cut:][cols].values.astype(float)
        ytr, yte = y[:cut], y[cut:]
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(sc.transform(Xtr), ytr)
        p = lr.predict(sc.transform(Xte)); s = lr.predict_proba(sc.transform(Xte))[:, 1]
        m = metrics(yte, p, s)
        out_rows.append(dict(task=f"bgl_{task_name}", split="temporal", model="LogReg",
                             features=fs_name, n_train=cut, n_test=len(d) - cut, **m))
        numbers[f"bgl_{task_name}_logreg_{fs_name.lower()}"] = m
numbers["bgl_hours_total"] = int(len(bgl))
numbers["bgl_alert_hour_rate"] = round(float(bgl["has_alert"].mean()), 4)

pd.DataFrame(out_rows).to_csv(RES / "model_results.csv", index=False)
with open(RES / "numbers.json", "w") as f:
    json.dump(numbers, f, indent=2)
print(json.dumps(numbers, indent=2))

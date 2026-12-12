#!/usr/bin/env python3
"""Figures + numbers.json from results CSVs only."""
import csv, json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
BASE = pathlib.Path(__file__).resolve().parent.parent
def read(p):
    return list(csv.DictReader(open(BASE/"results"/p)))
beir = read("beir_results.csv"); dense = read("beir_dense_minilm.csv") if (BASE/"results"/"beir_dense_minilm.csv").exists() else []
edgar = read("edgar_results.csv"); cap = read("edgar_dense_cap.csv")
allb = beir + dense
# Fig1 BEIR
methods = ["BM25","TFIDF","SVD256","MiniLM"]; datasets = ["nfcorpus","scifact"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, ds in zip(axes, datasets):
    vals = []
    for m in methods:
        r = [x for x in allb if x["dataset"] == ds and x["method"] == m]
        vals.append(float(r[0]["nDCG@10"]) if r else 0)
    ax.bar(methods, vals); ax.set_title(f"BEIR {ds}"); ax.set_ylabel("nDCG@10"); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(BASE/"figures"/"fig1_beir_ndcg.pdf"); plt.savefig(BASE/"figures"/"fig1_beir_ndcg.png", dpi=150); plt.close()
# Fig2 chunking
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, qset in zip(axes, ["section", "factoid"]):
    labels, fv, sv = [], [], []
    for m in ["BM25", "TFIDF"]:
        f = [x for x in edgar if x["experiment"]=="chunking" and x["corpus"]=="fixed" and x["query_set"]==qset and x["method"]==m]
        s = [x for x in edgar if x["experiment"]=="chunking" and x["corpus"]=="section" and x["query_set"]==qset and x["method"]==m]
        labels.append(m); fv.append(float(f[0]["nDCG@10"])); sv.append(float(s[0]["nDCG@10"]))
    x = np.arange(len(labels)); ax.bar(x-0.2, fv, 0.4, label="fixed"); ax.bar(x+0.2, sv, 0.4, label="section-aware")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_title(f"EDGAR {qset} queries"); ax.set_ylabel("nDCG@10"); ax.legend()
plt.tight_layout(); plt.savefig(BASE/"figures"/"fig2_chunking.pdf"); plt.savefig(BASE/"figures"/"fig2_chunking.png", dpi=150); plt.close()
# Fig3 scale
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for qset, marker in [("section","o"), ("factoid","s")]:
    rows = [x for x in edgar if x["experiment"]=="scale" and x["query_set"]==qset]
    rows.sort(key=lambda r: int(r["n_chunks"]))
    ax.plot([int(r["n_chunks"]) for r in rows], [float(r["nDCG@10"]) for r in rows], marker=marker, label=f"{qset} nDCG@10")
    ax.plot([int(r["n_chunks"]) for r in rows], [float(r["Recall@100"]) for r in rows], marker=marker, linestyle="--", label=f"{qset} Recall@100")
ax.set_xlabel("section-aware chunks indexed"); ax.set_ylabel("score"); ax.legend(fontsize=7); ax.set_title("BM25 vs corpus scale (EDGAR)")
plt.tight_layout(); plt.savefig(BASE/"figures"/"fig3_scale.pdf"); plt.savefig(BASE/"figures"/"fig3_scale.png", dpi=150); plt.close()
numbers = {"beir": allb, "edgar_chunking_and_scale": edgar, "edgar_dense_cap": cap}
json.dump(numbers, open(BASE/"results"/"numbers.json", "w"), indent=1)
print("figures done")

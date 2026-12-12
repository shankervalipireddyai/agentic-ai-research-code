#!/usr/bin/env python3
"""MiniLM dense on the same capped EDGAR sub-corpus as run_edgar.py's dense-cap
(first filings up to ~6,000 section-aware chunks; actual 5,159 chunks, 137 factoid
queries). Appends the MiniLM row to results/edgar_dense_cap.csv. Separate script
because transformer encoding on this shared CPU VM takes tens of minutes and
must not gate the sparse results."""
import gzip, json, csv, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from retrieval import topk_scores, metrics
BASE = pathlib.Path(__file__).resolve().parent.parent

def load(name):
    with gzip.open(BASE/"data"/f"edgar_chunks_{name}.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]

sect = load("section")
Q = json.load(open(BASE/"data"/"edgar_queries.json"))
acc_order = []
for c in sect:
    if c["accession"] not in acc_order: acc_order.append(c["accession"])
counts = {}
for c in sect: counts[c["accession"]] = counts.get(c["accession"], 0) + 1
sub_acc, total = [], 0
for a in acc_order:
    if total + counts[a] > 6000: break
    sub_acc.append(a); total += counts[a]
keep = set(sub_acc)
sub = [c for c in sect if c["accession"] in keep]
remap = {old: new for new, old in enumerate([i for i, c in enumerate(sect) if c["accession"] in keep])}
qs = []
for q in Q["factoid_queries"]:
    if q["accession"] in keep:
        qq = dict(q); qq["gold_section_idx"] = [remap[g] for g in q["gold_section_idx"]]; qs.append(qq)
print("cap chunks", len(sub), "queries", len(qs), flush=True)
import torch; torch.set_num_threads(2)
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
D = m.encode([c["text"] for c in sub], batch_size=64, show_progress_bar=False, normalize_embeddings=True)
print("docs encoded", D.shape, flush=True)
Qe = m.encode([q["query"] for q in qs], batch_size=64, show_progress_bar=False, normalize_embeddings=True)
qrels = {i: {g: 1 for g in q["gold_section_idx"]} for i, q in enumerate(qs)}
ranked, _ = topk_scores(Qe @ D.T, 100)
row = {"experiment": "dense_cap", "corpus": "section-cap6k", "query_set": "factoid",
       "n_chunks": len(sub), "method": "MiniLM", **metrics(ranked.tolist(), qrels)}
print("MiniLM cap", row, flush=True)
p = BASE/"results"/"edgar_dense_cap.csv"
rows = list(csv.DictReader(open(p)))
rows.append(row)
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("DONE")

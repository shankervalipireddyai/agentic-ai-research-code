#!/usr/bin/env python3
"""BEIR evaluation: NFCorpus + SciFact test splits, human qrels.
Methods: BM25, TF-IDF cosine, latent-dense SVD(256), MiniLM dense
(sentence-transformers all-MiniLM-L6-v2, CPU). Writes results/beir_results.csv
and results/beir_dense_minilm.csv (MiniLM separated so a failure there does not
lose the sparse runs)."""
import json, csv, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from retrieval import build_bm25, query_matrix, build_tfidf, build_svd, topk_scores, metrics
BASE = pathlib.Path(__file__).resolve().parent.parent

def load(ds):
    corpus = [json.loads(l) for l in open(BASE/"data"/"beir"/ds/"corpus.jsonl")]
    queries = {json.loads(l)["_id"]: json.loads(l)["text"] for l in open(BASE/"data"/"beir"/ds/"queries.jsonl")}
    qrels = {}
    for i, line in enumerate(open(BASE/"data"/"beir"/ds/"qrels"/"test.tsv")):
        if i == 0: continue
        q, d, s = line.rstrip("\n").split("\t")
        if int(s) > 0: qrels.setdefault(q, {})[d] = int(s)
    return corpus, queries, qrels

def run(ds):
    corpus, queries, qrels_raw = load(ds)
    doc_ids = [d["_id"] for d in corpus]; didx = {d: i for i, d in enumerate(doc_ids)}
    texts = [(d.get("title","") + " " + d.get("text","")).strip() for d in corpus]
    qids = [q for q in qrels_raw if q in queries]
    qtexts = [queries[q] for q in qids]
    qrels = {i: {didx[d]: s for d, s in qrels_raw[q].items() if d in didx} for i, q in enumerate(qids)}
    rows = []
    t0 = time.time()
    cv, W, idf = build_bm25(texts); Q = query_matrix(cv, qtexts, idf)
    ranked, _ = topk_scores(Q @ W.T, 100)
    rows.append({"dataset": ds, "method": "BM25", **metrics(ranked.tolist(), qrels)}); print(ds, "BM25", rows[-1], flush=True)
    tv, X = build_tfidf(texts); Qx = tv.transform(qtexts)
    from sklearn.preprocessing import normalize as nz
    ranked, _ = topk_scores(nz(Qx) @ X.T, 100)
    rows.append({"dataset": ds, "method": "TFIDF", **metrics(ranked.tolist(), qrels)}); print(ds, "TFIDF", rows[-1], flush=True)
    svd, D = build_svd(X); Qd = nz(svd.transform(Qx))
    ranked, _ = topk_scores(Qd @ D.T, 100)
    rows.append({"dataset": ds, "method": "SVD256", **metrics(ranked.tolist(), qrels)}); print(ds, "SVD", rows[-1], flush=True)
    print(ds, "elapsed", round(time.time()-t0,1), "docs", len(texts), "queries", len(qids), flush=True)
    return rows, texts, qtexts, qrels

def run_minilm(ds, texts, qtexts, qrels):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    D = m.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    Q = m.encode(qtexts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    ranked, _ = topk_scores(Q @ D.T, 100)
    r = {"dataset": ds, "method": "MiniLM", **metrics(ranked.tolist(), qrels)}
    print(ds, "MiniLM", r, flush=True)
    return r

def save(rows, name):
    if not rows: return
    with open(BASE/"results"/name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    import torch; torch.set_num_threads(2)
    allrows, dense_rows = [], []
    cache = {}
    for ds in ["nfcorpus", "scifact"]:
        rows, texts, qtexts, qrels = run(ds)
        allrows += rows; save(allrows, "beir_results.csv"); cache[ds] = (texts, qtexts, qrels)
    if "--minilm" in sys.argv:
        for ds in ["nfcorpus", "scifact"]:
            texts, qtexts, qrels = cache[ds]
            try:
                dense_rows.append(run_minilm(ds, texts, qtexts, qrels)); save(dense_rows, "beir_dense_minilm.csv")
            except Exception as e:
                print("MiniLM failed for", ds, repr(e), flush=True)
    print("DONE")

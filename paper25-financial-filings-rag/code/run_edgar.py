#!/usr/bin/env python3
"""EDGAR experiments.
E-A chunking: BM25 + TF-IDF on fixed vs section-aware corpora, section queries
and factoid queries separately (gold sets are chunking-specific).
E-B scale: section-aware corpus, filings added in provenance order; corpus sizes
are the nested chunk counts at 25% / 50% / 75% / 100% of filings; factoid+section
queries whose gold accession is inside the sub-corpus only.
E-C dense: MiniLM on a capped sub-corpus (first filings up to ~25k section-aware
chunks) for factoid queries, BM25/TF-IDF recomputed on the same sub-corpus for
an apples-to-apples dense comparison. Cap documented in BUILD_NOTES.
"""
import gzip, json, csv, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from retrieval import build_bm25, query_matrix, build_tfidf, topk_scores, metrics, rank_blocks
from sklearn.preprocessing import normalize as nz
BASE = pathlib.Path(__file__).resolve().parent.parent

def load(name):
    with gzip.open(BASE/"data"/f"edgar_chunks_{name}.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]

def eval_corpus(chunks, queries, gold_key, methods=("BM25", "TFIDF")):
    texts = [c["text"] for c in chunks]
    qtexts = [q["query"] for q in queries]
    qrels = {i: {g: 1 for g in q[gold_key]} for i, q in enumerate(queries)}
    out = {}
    if "BM25" in methods:
        cv, W, idf = build_bm25(texts); Q = query_matrix(cv, qtexts, idf)
        out["BM25"] = metrics(rank_blocks(Q, W), qrels); del cv, W, Q
    if "TFIDF" in methods:
        tv, X = build_tfidf(texts); Qx = nz(tv.transform(qtexts))
        out["TFIDF"] = metrics(rank_blocks(Qx, X), qrels); del tv, X, Qx
    return out

def save_rows(rows):
    with open(BASE/"results"/"edgar_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def main():
    sect, fixed = load("section"), load("fixed")
    Q = json.load(open(BASE/"data"/"edgar_queries.json"))
    rows = []
    for cname, chunks, gk in [("fixed", fixed, "gold_fixed_idx"), ("section", sect, "gold_section_idx")]:
        for qname, qs in [("section", Q["section_queries"]), ("factoid", Q["factoid_queries"])]:
            t0 = time.time(); res = eval_corpus(chunks, qs, gk)
            for m, r in res.items():
                rows.append({"experiment": "chunking", "corpus": cname, "query_set": qname,
                             "n_chunks": len(chunks), "method": m, **r})
                print("chunking", cname, qname, m, r, round(time.time()-t0, 1), flush=True)
            save_rows(rows)
    del fixed
    # scale: nested by filing order in section corpus (accession order of appearance)
    acc_order = []
    for c in sect:
        if c["accession"] not in acc_order: acc_order.append(c["accession"])
    for frac in [0.25, 0.5, 0.75, 1.0]:
        keep = set(acc_order[:max(1, int(len(acc_order)*frac))])
        sub = [c for c in sect if c["accession"] in keep]
        remap = {old: new for new, old in enumerate([i for i, c in enumerate(sect) if c["accession"] in keep])}
        for qname, qs0 in [("section", Q["section_queries"]), ("factoid", Q["factoid_queries"])]:
            qs = []
            for q in qs0:
                if q["accession"] in keep:
                    qq = dict(q); qq["gold_section_idx"] = [remap[g] for g in q["gold_section_idx"]]
                    qs.append(qq)
            res = eval_corpus(sub, qs, "gold_section_idx", methods=("BM25",))
            for m, r in res.items():
                rows.append({"experiment": "scale", "corpus": f"section-{int(frac*100)}pct", "query_set": qname,
                             "n_chunks": len(sub), "method": m, **r})
                print("scale", frac, qname, r, flush=True)
            save_rows(rows)
    # dense cap sub-corpus
    keep, n = [], 0
    for c in sect:
        if c["accession"] not in keep: keep.append(c["accession"])
    sub_acc, total = [], 0
    counts = {}
    for c in sect: counts[c["accession"]] = counts.get(c["accession"], 0) + 1
    for a in keep:
        if total + counts[a] > 6000: break
        sub_acc.append(a); total += counts[a]
    keep = set(sub_acc)
    sub = [c for c in sect if c["accession"] in keep]
    remap = {old: new for new, old in enumerate([i for i, c in enumerate(sect) if c["accession"] in keep])}
    qs = []
    for q in Q["factoid_queries"]:
        if q["accession"] in keep:
            qq = dict(q); qq["gold_section_idx"] = [remap[g] for g in q["gold_section_idx"]]; qs.append(qq)
    res = eval_corpus(sub, qs, "gold_section_idx")
    drows = [{"experiment": "dense_cap", "corpus": "section-cap6k", "query_set": "factoid",
              "n_chunks": len(sub), "method": m, **r} for m, r in res.items()]
    print("dense cap chunks", len(sub), "queries", len(qs), flush=True)
    # latent-dense SVD on the same sub-corpus
    try:
        from retrieval import build_svd
        tv, X = build_tfidf([c["text"] for c in sub]); Qx = nz(tv.transform([q["query"] for q in qs]))
        svd, D = build_svd(X); Qd = nz(svd.transform(Qx))
        qrels = {i: {g: 1 for g in q["gold_section_idx"]} for i, q in enumerate(qs)}
        ranked, _ = topk_scores(Qd @ D.T, 100)
        drows.append({"experiment": "dense_cap", "corpus": "section-cap6k", "query_set": "factoid",
                      "n_chunks": len(sub), "method": "SVD256", **metrics(ranked.tolist(), qrels)})
        print("SVD dense cap", drows[-1], flush=True)
    except Exception as e:
        print("SVD dense cap failed", repr(e), flush=True)
    with open(BASE/"results"/"edgar_dense_cap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0].keys())); w.writeheader(); w.writerows(drows)
    if "--minilm" in sys.argv:
        try:
            import torch; torch.set_num_threads(2)
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            D = m.encode([c["text"] for c in sub], batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            Qe = m.encode([q["query"] for q in qs], batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            qrels = {i: {g: 1 for g in q["gold_section_idx"]} for i, q in enumerate(qs)}
            ranked, _ = topk_scores(Qe @ D.T, 100)
            drows.append({"experiment": "dense_cap", "corpus": "section-cap6k", "query_set": "factoid",
                          "n_chunks": len(sub), "method": "MiniLM", **metrics(ranked.tolist(), qrels)})
            print("MiniLM dense cap", drows[-1], flush=True)
        except Exception as e:
            print("MiniLM dense cap failed", repr(e), flush=True)
    with open(BASE/"results"/"edgar_dense_cap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0].keys())); w.writeheader(); w.writerows(drows)
    print("DONE")

if __name__ == "__main__":
    main()

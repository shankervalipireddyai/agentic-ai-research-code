#!/usr/bin/env python3
"""Shared retrieval implementations: BM25 (sparse-matrix form), TF-IDF cosine,
and latent dense (truncated-SVD of TF-IDF). Metrics: nDCG@10, Recall@10/100, MRR@10.
BM25 formulation: Robertson/Spack Jones IDF, k1=1.5, b=0.75, computed as a
term-weight matrix W[d,t] = idf(t) * tf*(k1+1)/(tf + k1*(1-b+b*dl/avgdl));
query vector is idf-weighted term counts; score = dot product. This is the
standard BM25 ranking function evaluated with sparse linear algebra so the
full 100k-chunk corpus can be scored for all queries in one multiplication.
"""
import numpy as np, re
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

TOKEN = r"(?u)\b[a-z0-9][a-z0-9\.\$%]*\b"

def build_bm25(texts, max_features=400000):
    cv = CountVectorizer(token_pattern=TOKEN, lowercase=True, max_features=max_features)
    X = cv.fit_transform(texts).astype(np.float32)  # docs x terms CSR
    n, _ = X.shape
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    dl = np.asarray(X.sum(axis=1)).ravel(); avgdl = dl.mean()
    k1, b = 1.5, 0.75
    # apply BM25 tf saturation per non-zero entry
    X = X.tocsr()
    rows = np.repeat(np.arange(n), np.diff(X.indptr))
    denom = X.data + k1 * (1 - b + b * dl[rows] / avgdl)
    X.data = X.data * (k1 + 1) / denom
    W = X @ sparse.diags(idf.astype(np.float32))
    return cv, W.tocsr(), idf

def query_matrix(cv, queries, idf=None):
    Q = cv.transform(queries).astype(np.float32)
    if idf is not None:
        Q = Q @ sparse.diags(idf.astype(np.float32))
    return Q.tocsr()

def build_tfidf(texts, max_features=400000):
    tv = TfidfVectorizer(token_pattern=TOKEN, lowercase=True, max_features=max_features, sublinear_tf=True)
    X = tv.fit_transform(texts)
    return tv, normalize(X)

def build_svd(tfidf_X, n_components=256, seed=13):
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    D = normalize(svd.fit_transform(tfidf_X))
    return svd, D

def topk_scores(S, k=100):
    """S: dense ndarray (nq x nd) or sparse. Return indices of top-k per row."""
    if sparse.issparse(S): S = S.toarray()
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k-1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(np.take_along_axis(S, idx, axis=1), order, axis=1)

def rank_blocks(Q, M, k=100, block=256):
    """Rank queries in blocks: scores = Q_block @ M.T, keep top-k per query.
    Never materialises the full query x doc score matrix (OOM guard for
    2,674 queries x 63,303 chunks). Returns list of ranked doc-index lists."""
    out = []
    for s in range(0, Q.shape[0], block):
        S = Q[s:s+block] @ M.T
        if sparse.issparse(S): S = S.toarray()
        idx, _ = topk_scores(np.asarray(S, dtype=np.float32), k)
        out.extend(idx.tolist())
        del S
    return out

def metrics(ranked_ids, qrels):
    """ranked_ids: list of lists of doc indices in rank order (len>=100).
    qrels: dict qid_idx -> {doc_idx: grade}. Returns mean metrics dict."""
    ndcgs, r10s, r100s, mrrs = [], [], [], []
    for qi, rel in qrels.items():
        if not rel: continue
        ranked = ranked_ids[qi]
        gains = np.array([rel.get(d, 0) for d in ranked[:10]], dtype=float)
        dcg = np.sum(gains / np.log2(np.arange(2, 12)))
        ideal = np.sort(np.array(list(rel.values()), dtype=float))[::-1][:10]
        idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal)+2)))
        ndcgs.append(dcg/idcg if idcg > 0 else 0.0)
        nrel = sum(1 for v in rel.values() if v > 0)
        r10s.append(sum(1 for d in ranked[:10] if rel.get(d, 0) > 0)/nrel)
        r100s.append(sum(1 for d in ranked[:100] if rel.get(d, 0) > 0)/nrel)
        mrr = 0.0
        for rank, d in enumerate(ranked[:10], 1):
            if rel.get(d, 0) > 0: mrr = 1.0/rank; break
        mrrs.append(mrr)
    return {"nDCG@10": float(np.mean(ndcgs)), "Recall@10": float(np.mean(r10s)),
            "Recall@100": float(np.mean(r100s)), "MRR@10": float(np.mean(mrrs)), "n_queries": len(ndcgs)}

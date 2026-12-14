#!/usr/bin/env python
"""Paper 30, Arm 1: reviewer-handoff continuity on the real IEEE-CIS Fraud
Detection transactions (train_transaction.csv, 590,540 real transactions).

A first reviewer (R1, gradient-boosted triage) works a queue in arrival
order. At a handoff point a second, different reviewer (R2) takes over under
three state-transfer conditions: (a) full state, (b) scores only,
(c) no state. We measure decision agreement with the no-handoff baseline,
fraud recall, duplicate reviews, and queue steps.

All numbers come from this run; raw per-condition aggregates are written to
results/fraud_conditions.csv and results/numbers.json (merged by
enron_handoff.py / finalize step).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "train_transaction.csv"
RES = BASE / "results"
RES.mkdir(exist_ok=True)

RNG = np.random.default_rng(20261206)

# Triage policies. R2's thresholds differ slightly from R1's: a new reviewer
# is not a copy of the old one.
POLICY_R1 = dict(t_lo=0.05, t_mid=0.25, t_hi=0.50)
POLICY_R2 = dict(t_lo=0.08, t_mid=0.30, t_hi=0.45)

CAT_COLS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
            "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"]


def load_features():
    """Stream the 683 MB CSV in chunks into one preallocated float32 matrix.
    The file is already ordered by TransactionDT (verified below), so the
    temporal split needs no global sort. Imputation medians come from the
    first 100k rows."""
    head = pd.read_csv(DATA, nrows=3)
    drop = {"TransactionID", "isFraud", "TransactionDT"}
    cat = [c for c in CAT_COLS if c in head.columns]
    num = [c for c in head.columns if c not in drop and c not in cat]
    meta = pd.read_csv(DATA, usecols=["TransactionDT", "isFraud"])
    dt = meta["TransactionDT"].to_numpy()
    assert (np.diff(dt) >= 0).all(), "file is not time-ordered"
    y = meta["isFraud"].to_numpy()
    n = len(y)
    del meta
    arr = np.empty((n, len(num) + len(cat)), dtype=np.float32)
    row = 0
    for chunk in pd.read_csv(DATA, usecols=num, chunksize=60_000,
                             dtype=np.float32):
        k = len(chunk)
        arr[row:row + k, :len(num)] = chunk.to_numpy(dtype=np.float32)
        row += k
    for j, c in enumerate(cat):
        col = pd.read_csv(DATA, usecols=[c])[c].fillna("NA")
        codes, _ = pd.factorize(col)
        arr[:, len(num) + j] = codes.astype(np.float32)
        del col, codes
    sample = arr[:100_000, :len(num)]
    med = np.nanmedian(sample, axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    nan_mask = np.isnan(arr[:, :len(num)])
    if nan_mask.any():
        rows_idx, cols_idx = np.where(nan_mask)
        arr[rows_idx, cols_idx] = med[cols_idx]
    names = num + [c + "_code" for c in cat]
    return arr, y, names


def decide(scores, pol):
    """Two-threshold triage with a manual-review band.
    Returns (decision, steps): decision 1 = escalate, 0 = clear.
    Items in the review band cost one extra queue step and are resolved
    at the mid threshold."""
    s = np.asarray(scores)
    dec = np.where(s >= pol["t_mid"], 1, 0)
    dec = np.where(s >= pol["t_hi"], 1, dec)
    dec = np.where(s <= pol["t_lo"], 0, dec)
    in_band = (s > pol["t_lo"]) & (s < pol["t_hi"])
    steps = 1 + in_band.astype(int)
    return dec.astype(int), steps


def metrics(name, dec, steps, dup_mask, y, baseline_dec, baseline_recall):
    fraud = y == 1
    tp = int(((dec == 1) & fraud).sum())
    recall = tp / fraud.sum()
    return dict(
        condition=name,
        n_items=int(len(y)),
        agreement_with_baseline=float((dec == baseline_dec).mean()),
        fraud_recall=float(recall),
        fraud_recall_preserved_vs_baseline=float(recall / baseline_recall),
        fraud_escalated=tp,
        fraud_total=int(fraud.sum()),
        fraud_cleared=int(((dec == 0) & fraud).sum()),
        duplicate_review_rate=float(dup_mask.mean()),
        duplicate_reviews=int(dup_mask.sum()),
        total_queue_steps=int(steps.sum()),
        mean_steps_per_item=float(steps.mean()),
    )


def run_handoff(Xte, yte, s1, s2, frac):
    """One handoff experiment at queue fraction `frac`.
    s1: R1 scores on the whole queue; s2: R2 scores on the whole queue."""
    n = len(yte)
    k = int(n * frac)
    base_dec, base_steps = decide(s1, POLICY_R1)
    base_recall = ((base_dec == 1) & (yte == 1)).sum() / (yte == 1).sum()
    rows = [metrics("no_handoff_baseline", base_dec, base_steps,
                    np.zeros(n, bool), yte, base_dec, base_recall)]
    no_dup = np.zeros(n, bool)

    # (a) Full state: first-half decisions stand; R2 works the remainder.
    dec_a = base_dec.copy()
    d2, st2 = decide(s2[k:], POLICY_R2)
    dec_a[k:] = d2
    steps_a = base_steps.copy()
    steps_a[k:] = st2
    rows.append(metrics("full_state", dec_a, steps_a, no_dup, yte,
                        base_dec, base_recall))

    # (b) Scores only: R2 re-applies its own policy to R1's scores on the
    # worked half; worked items landing in R2's review band are re-reviewed
    # (duplicate) and decided by R2's own model score.
    dec_b = base_dec.copy()
    steps_b = base_steps.copy()
    pol_dec_b, _ = decide(s1[:k], POLICY_R2)  # R2 policy on inherited scores
    dec_b[:k] = pol_dec_b
    in_band = (s1[:k] > POLICY_R2["t_lo"]) & (s1[:k] < POLICY_R2["t_hi"])
    dup_b = np.zeros(n, bool)
    dup_b[:k] = in_band
    if in_band.any():
        d2b, _ = decide(s2[:k][in_band], POLICY_R2)
        dec_b[:k][in_band] = d2b
        steps_b[:k][in_band] += 1
    d2, st2 = decide(s2[k:], POLICY_R2)
    dec_b[k:] = d2
    steps_b[k:] = st2
    rows.append(metrics("scores_only", dec_b, steps_b, dup_b, yte,
                        base_dec, base_recall))

    # (c) No state: R2 re-triages everything with its own model.
    dec_c, steps_c = decide(s2, POLICY_R2)
    steps_c = steps_c + (np.arange(n) < k).astype(int)  # re-review of worked half
    dup_c = np.zeros(n, bool)
    dup_c[:k] = True
    rows.append(metrics("no_state", dec_c, steps_c, dup_c, yte,
                        base_dec, base_recall))
    return rows


def main():
    t0 = time.time()
    X, y, feat_names = load_features()
    n = len(y)
    cut = int(n * 0.70)
    Xtr, ytr = X[:cut], y[:cut]
    Xte, yte = X[cut:], y[cut:]
    print("loaded", flush=True)
    print(f"train={len(ytr)} queue={len(yte)} features={X.shape[1]} "
          f"fraud_rate_queue={yte.mean():.4f}", flush=True)

    r1 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                        max_depth=None, random_state=7)
    r1.fit(Xtr, ytr)
    print("R1 fitted", flush=True)
    s1 = r1.predict_proba(Xte)[:, 1]

    # R2: different configuration, trained on a seeded random 85% subsample
    # of the training period (a new reviewer has not seen exactly the same
    # case history). Contiguous-block fancy copies are avoided for memory.
    idx = np.sort(RNG.choice(len(ytr), size=int(0.85 * len(ytr)),
                             replace=False))
    r2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.12,
                                        max_leaf_nodes=63, l2_regularization=1.0,
                                        random_state=99)
    r2.fit(Xtr[idx], ytr[idx])
    del idx
    print("R2 fitted", flush=True)
    s2 = r2.predict_proba(Xte)[:, 1]

    rows = []
    for frac in (0.50, 0.25):
        r = run_handoff(Xte, yte, s1, s2, frac)
        for row in r:
            row["handoff_fraction"] = frac
        rows.extend(r)
        print(f"handoff@{frac} done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "fraud_conditions.csv", index=False)

    # Rationale features (for the full-state condition description):
    # permutation-free proxy -- split-gain importances are not exposed by
    # HistGradientBoosting; use correlation of each feature with R1 score
    # on the queue as the recorded "rationale" summary.
    corr = []
    for j, fn in enumerate(feat_names):
        xj = Xte[:, j]
        if xj.std() > 0:
            corr.append((fn, float(np.corrcoef(xj, s1)[0, 1])))
    corr.sort(key=lambda t: -abs(t[1]))
    top_rationale = [c[0] for c in corr[:10]]

    numbers = dict(
        dataset_total_transactions=int(n),
        train_transactions=int(len(ytr)),
        queue_transactions=int(len(yte)),
        queue_fraud=int(yte.sum()),
        queue_fraud_rate=float(yte.mean()),
        n_features=int(X.shape[1]),
        transactions_scored_total=int(len(ytr) * 2 + len(yte) * 2),
        top_rationale_features=top_rationale,
        runtime_seconds=round(time.time() - t0, 1),
    )
    with open(RES / "fraud_numbers.json", "w") as f:
        json.dump(numbers, f, indent=2)
    print(out.to_string())
    print(numbers)


if __name__ == "__main__":
    main()

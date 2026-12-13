"""Drift taxonomy + detector evaluation on REAL Socrata schema pairs.
Families = same normalised name (years stripped) within a portal, >=2 editions,
ordered by edition year (else creation time). Consecutive editions are compared.
Detector evaluation: breaking-change detection (removal / type change).
 - Naive detector: exact field-name diff; a rename looks like removal+addition -> false breaking alarm.
 - Fuzzy detector: pairs removed/added fields with same normalised display name or
   token similarity >=0.85 and same type as renames (non-breaking), rest as breaking.
Ground truth breaking label for a pair: at least one field whose normalised display
identity disappears or changes type, after manual-rule rename resolution using
display-name equality only (a stricter, independent rule than the fuzzy detector's
token-similarity rule). Effort model is a labelled model, not a measurement."""
import json, re, csv, os
import pandas as pd, numpy as np
from difflib import SequenceMatcher
BASE = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_csv(os.path.join(BASE, "results", "socrata_schemas.csv"))
def year_of(name):
    ys = [int(y) for y in re.findall(r"(?:19|20)\d\d", str(name))]
    return max(ys) if ys else None
def family_key(name):
    s = str(name).lower()
    s = re.sub(r"(?:19|20)\d\d", " ", s)
    s = re.sub(r"\bfy\s?\d{2}\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
df["year"] = df["name"].map(year_of)
df["family"] = df["name"].map(family_key)
df["sortkey"] = df["year"].fillna(0) * 10**13 + pd.to_numeric(df["created_at"], errors="coerce").fillna(0)
pairs = []
for (domain, fam), g in df.groupby(["domain", "family"]):
    if len(g) < 2: continue
    g = g.sort_values("sortkey")
    rows = list(g.itertuples())
    for a, b in zip(rows, rows[1:]):
        ca = {c["name"]: c for c in json.loads(a.columns_json)}
        cb = {c["name"]: c for c in json.loads(b.columns_json)}
        added = set(cb) - set(ca); removed = set(ca) - set(cb)
        typechg = {k for k in set(ca) & set(cb) if ca[k]["type"] != cb[k]["type"]}
        # rename resolution: display-name equality (ground-truth rule)
        renames_gt = []
        for r in list(removed):
            for ad in list(added):
                if ca[r]["display"].strip().lower() == cb[ad]["display"].strip().lower() and ca[r]["type"] == cb[ad]["type"]:
                    renames_gt.append((r, ad)); removed.discard(r); added.discard(ad); break
        # fuzzy detector: token similarity on field names
        rem_f, add_f, ren_f = set(removed) | {r for r, _ in renames_gt}, set(added) | {a for _, a in renames_gt}, []
        ca_all = {c["name"]: c for c in json.loads(a.columns_json)}; cb_all = {c["name"]: c for c in json.loads(b.columns_json)}
        for r in list(rem_f):
            best, bs = None, 0
            for ad in add_f:
                s = SequenceMatcher(None, r, ad).ratio()
                if s > bs: bs, best = s, ad
            if best and bs >= 0.85 and ca_all[r]["type"] == cb_all[best]["type"]:
                ren_f.append((r, best)); rem_f.discard(r); add_f.discard(best)
        breaking_gt = int(len(removed) + len(typechg) > 0)
        breaking_naive = int(len(rem_f) + len(ren_f) + len(typechg) > 0)
        breaking_fuzzy = int(len(rem_f) + len(typechg) > 0)
        n_changes = len(added) + len(removed) + len(typechg) + len(renames_gt)
        effort = 3 * len(removed) + 3 * len(typechg) + 2 * len(renames_gt) + 1 * len(added)
        pairs.append({"domain": domain, "family": fam[:80], "from_id": a.dataset_id, "to_id": b.dataset_id,
            "from_year": a.year, "to_year": b.year, "n_from": len(ca_all), "n_to": len(cb_all),
            "added": len(added), "removed": len(removed), "renamed": len(renames_gt), "type_changed": len(typechg),
            "total_changes": n_changes, "effort_points": effort,
            "breaking_gt": breaking_gt, "breaking_naive": breaking_naive, "breaking_fuzzy": breaking_fuzzy,
            "jaccard_dist": round(1 - len(set(ca_all) & set(cb_all)) / max(1, len(set(ca_all) | set(cb_all))), 4)})
p = pd.DataFrame(pairs)
p.to_csv(os.path.join(BASE, "results", "drift_pairs.csv"), index=False)
def pr(pred, gt):
    tp = int(((p[pred] == 1) & (p[gt] == 1)).sum()); fp = int(((p[pred] == 1) & (p[gt] == 0)).sum()); fn = int(((p[pred] == 0) & (p[gt] == 1)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4)}
nums = {
 "snapshots": int(len(df)), "domains": {k: int(v) for k, v in df["domain"].value_counts().items()},
 "median_columns": float(df["n_columns"].median()), "mean_columns": round(float(df["n_columns"].mean()), 2),
 "families_ge2": int(p["family"].nunique()) if len(p) else 0, "pairs_compared": int(len(p)),
 "pairs_zero_drift": int((p["total_changes"] == 0).sum()) if len(p) else 0,
 "pct_pairs_zero_drift": round(100 * float((p["total_changes"] == 0).mean()), 1) if len(p) else None,
 "total_changes_all": int(p["total_changes"].sum()) if len(p) else 0,
 "change_type_totals": {c: int(p[c].sum()) for c in ["added", "removed", "renamed", "type_changed"]} if len(p) else {},
 "mean_changes_per_pair": round(float(p["total_changes"].mean()), 2) if len(p) else None,
 "median_changes_per_pair": float(p["total_changes"].median()) if len(p) else None,
 "mean_jaccard_dist": round(float(p["jaccard_dist"].mean()), 4) if len(p) else None,
 "breaking_pairs": int(p["breaking_gt"].sum()) if len(p) else 0,
 "detector_naive": pr("breaking_naive", "breaking_gt") if len(p) else {},
 "detector_fuzzy": pr("breaking_fuzzy", "breaking_gt") if len(p) else {},
 "effort_mean": round(float(p["effort_points"].mean()), 2) if len(p) else None,
 "effort_median": float(p["effort_points"].median()) if len(p) else None,
 "effort_max": int(p["effort_points"].max()) if len(p) else None,
 "effort_corr_changes": round(float(np.corrcoef(p["effort_points"], p["total_changes"])[0, 1]), 3) if len(p) > 2 else None,
}
json.dump(nums, open(os.path.join(BASE, "results", "socrata_numbers.json"), "w"), indent=2)
print(json.dumps(nums, indent=2))

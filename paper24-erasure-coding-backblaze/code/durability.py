#!/usr/bin/env python3
"""Paper 24, stage 2: durability MODEL fed by stage-1 empirical AFRs.

This is a model, not a measurement. Failure rates are the empirical AFRs
computed from Backblaze Drive Stats in stage 1 (fleet mean, model median,
upper-quartile model, worst large model, fleet 95% CI upper bound) plus the
single assumed rate used by the predecessor paper (1.57%) for comparison.
Per-stripe MTTDL comes from the standard birth-death Markov chain used in
Paper 11: states 0..m failed fragments, failure rate (n-j)*lambda, one
repair stream at rate mu = 1/MTTR. MTTR follows from a stated drive size,
fill fraction and rebuild bandwidth; sensitivity over bandwidth is reported.
"""
import csv, json, math, os
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

# ---------- load empirical scenarios ----------
fleet = {}
with open(os.path.join(RES, "afr_fleet.csv")) as fh:
    for row in csv.DictReader(fh):
        if row["scope"] == "fleet_all_quarters":
            fleet = row
models = []
with open(os.path.join(RES, "afr_by_model.csv")) as fh:
    for row in csv.DictReader(fh):
        models.append(row)

fleet_afr = float(fleet["afr_pct"]); fleet_hi = float(fleet["afr_hi95"])
big = [m for m in models if int(m["drive_days"]) >= 1_000_000]
big_afrs = sorted(float(m["afr_pct"]) for m in big)
def pct(p, xs):
    return xs[min(len(xs) - 1, max(0, int(math.ceil(p * len(xs))) - 1))]
scenarios = {
    "fleet_mean_empirical": fleet_afr,
    "fleet_ci95_upper": fleet_hi,
    "model_median_big": pct(0.50, big_afrs),
    "model_p75_big": pct(0.75, big_afrs),
    "model_p90_big": pct(0.90, big_afrs),
    "worst_big_model": big_afrs[-1],
    "paper11_assumed_1.57": 1.57,
}
worst_model_name = max(big, key=lambda m: float(m["afr_pct"]))["model"]

# ---------- schemes: (name, k, m); replication as k=1 ----------
SCHEMES = [
    ("REP2", 1, 1), ("REP3", 1, 2),
    ("RS(6,3)", 6, 3), ("RS(8,3)", 8, 3), ("RS(10,4)", 10, 4),
    ("RS(12,4)", 12, 4), ("RS(14,4)", 14, 4), ("RS(16,4)", 16, 4),
]

DRIVE_TB = 16.0          # representative modern drive in the fleet data
FILL = 0.80              # fraction of the drive holding stripe fragments
FRAG_MB = 64.0           # fragment size, as in Paper 11

def mttdl_years(n, m, lam_per_year, mu_per_year):
    """Mean time to absorption (data loss) from state 0, birth-death chain."""
    # states 0..m transient, m+1 absorbing. Solve (I-Q) t = 1 for transient block.
    size = m + 1
    A = np.zeros((size, size)); b = np.ones(size)
    for j in range(size):
        a = (n - j) * lam_per_year          # j -> j+1
        d = mu_per_year if j >= 1 else 0.0  # j -> j-1 (single repair stream)
        A[j, j] = a + d
        if j + 1 < size: A[j, j + 1] = -a
        if j - 1 >= 0: A[j, j - 1] = -d
    t = np.linalg.solve(A, b)
    return float(t[0])

rows = []
for bw_mbs in (50, 200, 800):
    used_bytes = DRIVE_TB * 1e12 * FILL
    mttr_h = used_bytes / (bw_mbs * 1e6) / 3600.0
    mu = 8766.0 / mttr_h  # repairs per year
    for sname, afr in scenarios.items():
        lam = afr / 100.0  # per drive per year
        for name, k, m in SCHEMES:
            n = k + m
            mt = mttdl_years(n, m, lam, mu)
            p_loss = 1 - math.exp(-1.0 / mt) if mt < 1e300 else 0.0
            nines = -math.log10(p_loss) if p_loss > 0 else float("inf")
            stripes_per_pb = 1e15 / (k * FRAG_MB * 1e6)
            exp_loss_pb = p_loss * stripes_per_pb
            # rebuild traffic: per drive failure, RS reads k x bytes-lost;
            # replication reads 1 x bytes-lost. Per usable PB per year:
            # simpler: drives holding one usable PB = PB_bytes*n/(k*used_per_drive)
            drives_per_pb = 1e15 * n / (k * used_bytes)
            fails_per_year = drives_per_pb * lam
            read_amp = k if k > 1 else 1
            traffic_tb_yr = fails_per_year * read_amp * used_bytes / 1e12
            rows.append({
                "rebuild_bw_mbs": bw_mbs, "mttr_hours": round(mttr_h, 2),
                "scenario": sname, "afr_pct": afr, "scheme": name, "k": k, "m": m, "n": n,
                "storage_overhead": round(n / k, 3),
                "mttdl_years": f"{mt:.6g}", "annual_loss_prob_per_stripe": f"{p_loss:.6g}",
                "nines": (f"{nines:.2f}" if math.isfinite(nines) else ">16"),
                "expected_stripe_losses_per_usable_pb_year": f"{exp_loss_pb:.6g}",
                "rebuild_traffic_tb_per_usable_pb_year": round(traffic_tb_yr, 2),
            })

with open(os.path.join(RES, "durability_grid.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

meta = {"scenarios_afr_pct": scenarios, "worst_big_model": worst_model_name,
        "n_big_models_ge_1M_drivedays": len(big),
        "drive_tb": DRIVE_TB, "fill": FILL, "fragment_mb": FRAG_MB,
        "model_note": "Markov birth-death MTTDL model; inputs are empirical AFRs from stage 1. Model output, not measurement."}
with open(os.path.join(RES, "durability_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)
print(json.dumps(meta, indent=2))
print(f"grid rows: {len(rows)}")

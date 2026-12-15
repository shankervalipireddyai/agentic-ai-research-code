#!/usr/bin/env python3
"""Paper 24, stage 1: empirical AFR from real Backblaze Drive Stats CSVs.

Streams every daily CSV in the downloaded quarter archives (zip files read
directly, nothing extracted). The current schema has ~197 columns; only five
are needed (serial_number, model, capacity_bytes, failure, smart_9_raw), so
rows are parsed as raw bytes with a bounded split — the column positions are
read from each file's own header, never assumed. Aggregates drive-days and
failures fleet-wide, per model, per capacity class and per power-on-age bin,
and writes AFRs with exact Poisson confidence intervals.
One CSV row = one drive-day. No row is invented, duplicated or sampled.
"""
import csv, glob, json, math, os, sys, zipfile
from collections import defaultdict

SOURCES = sys.argv[1:]  # .zip archives and/or extracted dirs
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

try:
    from scipy.stats import chi2
    def chi2_ppf(p, df):
        return float(chi2.ppf(p, df))
except Exception:
    from statistics import NormalDist
    def chi2_ppf(p, df):
        z = NormalDist().inv_cdf(p)
        t = 1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))
        return df * t ** 3

def poisson_ci(k, alpha=0.05):
    lo = 0.0 if k == 0 else 0.5 * chi2_ppf(alpha / 2, 2 * k)
    hi = 0.5 * chi2_ppf(1 - alpha / 2, 2 * (k + 1))
    return lo, hi

def afr_row(name, days, fails, extra=""):
    if isinstance(name, bytes):
        name = name.decode("utf-8", "replace")
    afr = fails / days * 365 * 100 if days else 0.0
    lo_c, hi_c = poisson_ci(fails)
    lo = lo_c / days * 365 * 100 if days else 0.0
    hi = hi_c / days * 365 * 100 if days else 0.0
    return [name, days, fails, f"{afr:.4f}", f"{lo:.4f}", f"{hi:.4f}", extra]

def byte_sources(d):
    if d.endswith(".zip"):
        zf = zipfile.ZipFile(d)
        for name in sorted(zf.namelist()):
            if name.endswith(".csv"):
                yield name, zf.open(name)
    else:
        for path in sorted(glob.glob(os.path.join(d, "*.csv"))):
            yield path, open(path, "rb")

fleet_days = fleet_fails = 0
serials = set()
model_days = defaultdict(int); model_fails = defaultdict(int); model_serials = defaultdict(set)
cap_days = defaultdict(int); cap_fails = defaultdict(int)
age_bins = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,10),(10,100)]
age_days = defaultdict(int); age_fails = defaultdict(int)
quarter_stats = {}
n_files = 0

for src in SOURCES:
    qname = os.path.basename(src.rstrip("/")).replace(".zip", "")
    q_days = q_fails = 0
    for name, fh in byte_sources(src):
        n_files += 1
        with fh:
            header = fh.readline().decode("utf-8", "replace").strip().split(",")
            idx = {c: i for i, c in enumerate(header)}
            i_sn = idx["serial_number"]; i_mo = idx["model"]
            i_cap = idx["capacity_bytes"]; i_f = idx["failure"]
            i_poh = idx.get("smart_9_raw")
            need = max(i_sn, i_mo, i_cap, i_f, i_poh or 0)
            for line in fh:
                parts = line.split(b",", need + 1)
                if len(parts) <= need:
                    continue
                fail = 1 if parts[i_f] == b"1" else 0
                fleet_days += 1; fleet_fails += fail; q_days += 1; q_fails += fail
                sn = parts[i_sn]
                if sn: serials.add(sn)
                model = parts[i_mo]
                model_days[model] += 1; model_fails[model] += fail
                if sn: model_serials[model].add(sn)
                try: cap_tb = int(int(parts[i_cap]) / 1e12 + 0.5)
                except Exception: cap_tb = 0
                cap_days[cap_tb] += 1; cap_fails[cap_tb] += fail
                if i_poh is not None:
                    try:
                        yrs = int(parts[i_poh]) / 8766.0
                        for lo_b, hi_b in age_bins:
                            if lo_b <= yrs < hi_b:
                                age_days[(lo_b,hi_b)] += 1; age_fails[(lo_b,hi_b)] += fail
                                break
                    except Exception:
                        pass
    quarter_stats[qname] = {"drive_days": q_days, "failures": q_fails}
    print(f"done {qname}: {q_days} drive-days, {q_fails} failures", flush=True)

with open(os.path.join(OUT, "afr_fleet.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scope","drive_days","failures","afr_pct","afr_lo95","afr_hi95","note"])
    w.writerow(afr_row("fleet_all_quarters", fleet_days, fleet_fails, f"distinct_serials={len(serials)}"))
    for q, s in sorted(quarter_stats.items()):
        w.writerow(afr_row(q, s["drive_days"], s["failures"]))

with open(os.path.join(OUT, "afr_by_model.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model","drive_days","failures","afr_pct","afr_lo95","afr_hi95","distinct_serials"])
    for m in sorted(model_days, key=lambda m: -model_days[m]):
        r = afr_row(m, model_days[m], model_fails[m]); w.writerow(r[:6] + [len(model_serials[m])])

with open(os.path.join(OUT, "afr_by_capacity.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["capacity_tb_nominal","drive_days","failures","afr_pct","afr_lo95","afr_hi95","note"])
    for c in sorted(cap_days):
        w.writerow(afr_row(str(c), cap_days[c], cap_fails[c]))

with open(os.path.join(OUT, "afr_by_age.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["age_bin_years","drive_days","failures","afr_pct","afr_lo95","afr_hi95","note"])
    for b in age_bins:
        w.writerow(afr_row(f"{b[0]}-{b[1]}", age_days[b], age_fails[b], "age from smart_9_raw power-on hours"))

meta = {"files_processed": n_files, "drive_days_total": fleet_days,
        "failures_total": fleet_fails, "distinct_serials": len(serials),
        "fleet_afr_pct": fleet_fails / fleet_days * 365 * 100,
        "quarters": quarter_stats, "n_models": len(model_days)}
with open(os.path.join(OUT, "empirical_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)
print(json.dumps(meta, indent=2))

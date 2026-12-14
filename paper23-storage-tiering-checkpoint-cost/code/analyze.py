#!/usr/bin/env python3
"""Paper 23: characterise Alibaba cluster-trace-v2018 batch_task (REAL trace)
and evaluate tiering + checkpoint policies under a CLEARLY LABELLED cost model
whose inputs (durations, plan_mem, instance_num, job recurrence) are the
trace's empirical values. Model output is NOT measured production data.

Trace schema (github.com/alibaba/clusterdata, cluster-trace-v2018/README):
 task_name, instance_num, job_name, task_type, status, start_time, end_time,
 plan_cpu, plan_mem   (plan_cpu/plan_mem are per-instance planned resources;
 plan_mem is normalised so 1.0 = one machine's memory)
"""
import json, time
import numpy as np, pandas as pd

BASE = "."
TRACE = f"{BASE}/data/batch_task.csv"
OUT = f"{BASE}/results"
COLS = ["task_name","instance_num","job_name","task_type","status",
        "start_time","end_time","plan_cpu","plan_mem"]

# ---- labelled MODEL parameters (assumptions, not measurements) ----
GB_PER_MMU   = 256.0     # assume 1 machine-memory unit = 256 GB server memory
PRICE = {"hot":0.023, "warm":0.0125, "cold":0.0010}   # USD / GB-month, illustrative public-list ratios
MONTH_S = 30*86400.0
TRANSITION_FEE_PER_OBJECT = 0.00005  # USD per object transition (modelled, per-request pricing style)
RETENTIONS = {"1h":3600.0, "24h":86400.0, "7d":604800.0}
CKPT_BW_GBps = 0.5       # effective per-task checkpoint write bandwidth (model)
MTBF_S = 24*3600.0       # job-level mean time between failures (model)
RESTART_S = 60.0         # restart cost (model)
FIXED_TAUS = [60.0, 300.0, 900.0, 3600.0]

t0=time.time()
# ---------- pass 1: job recurrence + global counts ----------
job_counts = {}
total_rows = 0; status_counts = {}
reader = pd.read_csv(TRACE, names=COLS, usecols=["job_name","status"], chunksize=2_000_000)
for ch in reader:
    total_rows += len(ch)
    for k,v in ch.status.value_counts().items(): status_counts[k]=status_counts.get(k,0)+int(v)
    for k,v in ch.job_name.value_counts().items(): job_counts[k]=job_counts.get(k,0)+int(v)
n_jobs = len(job_counts)
rec = pd.Series(job_counts)
print(f"pass1 rows={total_rows} jobs={n_jobs} elapsed={time.time()-t0:.1f}s", flush=True)

# ---------- pass 2: characterisation + policy aggregates ----------
dur_hist_edges = np.logspace(0, 6, 25)          # 1s .. 1e6 s
dur_hist = np.zeros(len(dur_hist_edges)-1, dtype=np.int64)
size_hist_edges = np.logspace(-3, 7, 21)        # MMU
size_hist = np.zeros(len(size_hist_edges)-1, dtype=np.int64)
n_valid=0; n_bad_dur=0; n_missing=0
dur_sum=0.0; dur_vals_small=[]                 # reservoir for quantiles (first 2M valid)
size_sum=0.0
tier = {w: {"allhot":0.0,"age":0.0,"freq":0.0,
            "age_transfers":0.0,"freq_transfers":0.0,
            "age_cold_gb_s":0.0,"freq_cold_gb_s":0.0,"total_gb_s":0.0,
            "age_gb_moved":0.0,"freq_gb_moved":0.0,"age_ntrans":0.0,"freq_ntrans":0.0} for w in RETENTIONS}
ck_classes = {"600-3600s":[600,3600], "3600-21600s":[3600,21600],
              "21600-86400s":[21600,86400], ">86400s":[86400, np.inf]}
ck = {k: {"n":0, "w":0.0, **{f"waste_fixed_{int(t)}":0.0 for t in FIXED_TAUS},
          "waste_yd":0.0, "tau_yd_sum":0.0, "c_sum":0.0} for k in ck_classes}
reader = pd.read_csv(TRACE, names=COLS, chunksize=2_000_000)
for ch in reader:
    d = (ch.end_time - ch.start_time).astype(float)
    ok = d.notna() & ch.plan_mem.notna() & ch.instance_num.notna()
    n_missing += int((~ok).sum())
    ch = ch[ok]; d = d[ok]
    good = d > 0
    n_bad_dur += int((~good).sum())
    ch = ch[good]; d = d[good].to_numpy()
    n_valid += len(ch)
    size_mmu = (ch.plan_mem * ch.instance_num).to_numpy()   # footprint proxy, machine-memory units
    size_gb = size_mmu * GB_PER_MMU
    dur_sum += float(d.sum()); size_sum += float(size_mmu.sum())
    if len(dur_vals_small) < 2_000_000:
        dur_vals_small.extend(d[:2_000_000-len(dur_vals_small)].tolist())
    dur_hist += np.histogram(d, bins=dur_hist_edges)[0]
    size_hist += np.histogram(size_mmu, bins=size_hist_edges)[0]
    recur = ch.job_name.map(job_counts).to_numpy(dtype=float)
    frequent = recur >= 10          # job with >=10 tasks in the 8-day trace (trace-derived)
    for wname, W in RETENTIONS.items():
        alive = d + W
        gb_s = size_gb * alive
        T = tier[wname]; T["total_gb_s"] += float(gb_s.sum())
        # all-hot
        T["allhot"] += float((gb_s / MONTH_S * PRICE["hot"]).sum())
        # age-based: hot 1h, warm to 24h, cold after; 2 demotions max
        hot_s = np.minimum(alive, 3600.0)
        warm_s = np.minimum(np.maximum(alive-3600.0, 0.0), 86400.0-3600.0)
        cold_s = np.maximum(alive-86400.0, 0.0)
        cost_age = size_gb*(hot_s*PRICE["hot"]+warm_s*PRICE["warm"]+cold_s*PRICE["cold"])/MONTH_S
        dem_age = (alive>3600).astype(float) + (alive>86400).astype(float)
        T["age"] += float(cost_age.sum()); T["age_transfers"] += float((dem_age*TRANSITION_FEE_PER_OBJECT).sum()); T["age_gb_moved"] += float((dem_age*size_gb).sum()); T["age_ntrans"] += float(dem_age.sum())
        T["age_cold_gb_s"] += float((size_gb*cold_s).sum())
        # frequency-aware: frequent jobs hot 24h then warm; others hot 10min then cold
        hot_f = np.where(frequent, np.minimum(alive,86400.0), np.minimum(alive,600.0))
        warm_f = np.where(frequent, np.maximum(alive-86400.0,0.0), 0.0)
        cold_f = np.where(frequent, 0.0, np.maximum(alive-600.0,0.0))
        cost_f = size_gb*(hot_f*PRICE["hot"]+warm_f*PRICE["warm"]+cold_f*PRICE["cold"])/MONTH_S
        dem_f = np.where(frequent, (alive>86400).astype(float), (alive>600).astype(float))
        T["freq"] += float(cost_f.sum()); T["freq_transfers"] += float((dem_f*TRANSITION_FEE_PER_OBJECT).sum()); T["freq_gb_moved"] += float((dem_f*size_gb).sum()); T["freq_ntrans"] += float(dem_f.sum())
        T["freq_cold_gb_s"] += float((size_gb*cold_f).sum())
    # checkpoint model on tasks with D>=600s
    mask = d >= 600
    if mask.any():
        dd = d[mask]; cc = (ch.plan_mem.to_numpy()[mask] * GB_PER_MMU) / CKPT_BW_GBps  # per-instance shard write time C (s); instances write in parallel
        wgt = ch.instance_num.to_numpy()[mask]
        for k,(lo,hi) in ck_classes.items():
            m = (dd>=lo)&(dd<hi)
            if not m.any(): continue
            A = ck[k]; A["n"] += int(m.sum()); A["w"] += float(wgt[m].sum())
            for tau in FIXED_TAUS:
                waste = cc[m]/tau + (tau/2.0+RESTART_S)/MTBF_S
                A[f"waste_fixed_{int(tau)}"] += float((waste*wgt[m]).sum())
            tau_yd = np.clip(np.sqrt(2*cc[m]*MTBF_S), 10.0, dd[m]/2.0)
            waste_yd = cc[m]/tau_yd + (tau_yd/2.0+RESTART_S)/MTBF_S
            A["waste_yd"] += float((waste_yd*wgt[m]).sum())
            A["tau_yd_sum"] += float((tau_yd*wgt[m]).sum()); A["c_sum"] += float((cc[m]*wgt[m]).sum())
    print(f"pass2 cumulative valid={n_valid} elapsed={time.time()-t0:.1f}s", flush=True)

dur_q = np.quantile(np.array(dur_vals_small), [0.5,0.9,0.99])
# ---------- outputs ----------
rows=[]
for wname in RETENTIONS:
    T=tier[wname]
    rows.append({"retention":wname, "policy":"all-hot",
                 "storage_cost_usd_model":T["allhot"], "transfer_cost_usd_model":0.0,
                 "total_cost_usd_model":T["allhot"], "cold_share_of_gb_s":0.0})
    rows.append({"retention":wname, "policy":"age-based",
                 "storage_cost_usd_model":T["age"], "transfer_cost_usd_model":T["age_transfers"],
                 "total_cost_usd_model":T["age"]+T["age_transfers"],
                 "cold_share_of_gb_s":T["age_cold_gb_s"]/T["total_gb_s"],
                 "gb_moved":T["age_gb_moved"], "n_transitions":T["age_ntrans"],
                 "breakeven_migration_usd_per_GB": (T["allhot"]-T["age"])/T["age_gb_moved"] if T["age_gb_moved"]>0 else None,
                 "relative_total_cost": (T["age"]+T["age_transfers"])/T["allhot"]})
    rows.append({"retention":wname, "policy":"frequency-aware",
                 "storage_cost_usd_model":T["freq"], "transfer_cost_usd_model":T["freq_transfers"],
                 "total_cost_usd_model":T["freq"]+T["freq_transfers"],
                 "cold_share_of_gb_s":T["freq_cold_gb_s"]/T["total_gb_s"],
                 "gb_moved":T["freq_gb_moved"], "n_transitions":T["freq_ntrans"],
                 "breakeven_migration_usd_per_GB": (T["allhot"]-T["freq"])/T["freq_gb_moved"] if T["freq_gb_moved"]>0 else None,
                 "relative_total_cost": (T["freq"]+T["freq_transfers"])/T["allhot"]})
tier_df = pd.DataFrame(rows); tier_df.to_csv(f"{OUT}/tiering_costs.csv", index=False)

ck_rows=[]
for k,A in ck.items():
    if A["n"]==0: continue
    r={"duration_class":k, "n_tasks":A["n"], "instance_weight":A["w"],
       "mean_write_time_s":A["c_sum"]/A["w"], "mean_young_daly_tau_s":A["tau_yd_sum"]/A["w"],
       "waste_young_daly":A["waste_yd"]/A["w"]}
    for tau in FIXED_TAUS: r[f"waste_fixed_{int(tau)}"] = A[f"waste_fixed_{int(tau)}"]/A["w"]
    ck_rows.append(r)
pd.DataFrame(ck_rows).to_csv(f"{OUT}/checkpoint_waste.csv", index=False)
pd.DataFrame({"bin_left_s":dur_hist_edges[:-1],"bin_right_s":dur_hist_edges[1:],"count":dur_hist}).to_csv(f"{OUT}/duration_hist.csv", index=False)
pd.DataFrame({"bin_left_mmu":size_hist_edges[:-1],"bin_right_mmu":size_hist_edges[1:],"count":size_hist}).to_csv(f"{OUT}/size_hist.csv", index=False)
pd.DataFrame({"status":list(status_counts.keys()),"count":list(status_counts.values())}).to_csv(f"{OUT}/status_counts.csv", index=False)

numbers = {
 "trace_rows_total": int(total_rows), "trace_rows_valid_duration_and_plan": int(n_valid),
 "rows_excluded_nonpositive_duration": int(n_bad_dur), "rows_excluded_missing_plan": int(n_missing),
 "distinct_jobs": int(n_jobs),
 "job_recurrence_quantiles": {str(q): float(rec.quantile(q)) for q in [0.5,0.9,0.99]},
 "jobs_with_ge10_tasks_frac": float((rec>=10).mean()),
 "mean_duration_s_valid": dur_sum/max(n_valid,1),
 "duration_quantiles_s_first2M_valid": {"p50":float(dur_q[0]),"p90":float(dur_q[1]),"p99":float(dur_q[2])},
 "mean_size_proxy_mmu": size_sum/max(n_valid,1),
 "status_counts": status_counts,
 "model_parameters": {"GB_PER_MMU":GB_PER_MMU, "prices_usd_per_GB_month":PRICE,
   "transition_fee_per_object_usd":TRANSITION_FEE_PER_OBJECT, "ckpt_bw_GBps":CKPT_BW_GBps,
   "MTBF_s":MTBF_S, "restart_s":RESTART_S, "retentions_s":{k:v for k,v in RETENTIONS.items()}},
 "tiering": rows,
 "checkpoint": ck_rows,
 "wall_s": time.time()-t0,
}
with open(f"{OUT}/numbers.json","w") as f: json.dump(numbers,f,indent=2)
print(json.dumps({k:numbers[k] for k in ["trace_rows_total","trace_rows_valid_duration_and_plan","distinct_jobs","mean_duration_s_valid"]},indent=1))
print(tier_df.to_string()); print(pd.DataFrame(ck_rows).to_string())
print(f"DONE wall={time.time()-t0:.1f}s")

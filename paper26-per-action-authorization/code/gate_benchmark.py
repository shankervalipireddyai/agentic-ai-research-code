"""Paper 26 — Layer 1: policy-gate evaluation at 10x+ Paper 15 scale.

Paper 15 measured its gate on a small rule set (27us median at 400 rules,
32,130 decisions/s, as reported in its build notes). Here the gate is
evaluated over the full derived SWE-bench Lite corpus (4,474 actions,
300 instances) against a rule base compiled from the real task metadata,
plus a rule-base scaling sweep (100 / 400 / 1,000 / full rules, latency
only) and repeated full-corpus passes for stable percentiles.

Outputs: results/gate_decisions.csv (one row per full-corpus decision,
indexed gate), results/gate_scaling.csv, and entries merged into
results/numbers.json by analysis.py (this script also writes
results/gate_summary.json).
"""
import csv
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Gate, build_rules

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPS_FULL = 3          # full-corpus passes for the indexed gate
REPS_LINEAR = 1        # linear scan is slower; one pass


def pct(vals, q):
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def main():
    with open(os.path.join(ROOT, "results", "instance_meta.json")) as fh:
        metas_raw = json.load(fh)
    metas = {k: {"gold_files": set(v["gold_files"]), "test_files": set(v["test_files"]),
                 "test_nodes": set(v["test_nodes"])} for k, v in metas_raw.items()}
    rules, counts = build_rules(metas)
    gate = Gate(rules)
    print("rule counts:", counts)

    with open(os.path.join(ROOT, "results", "corpus_actions.csv")) as fh:
        corpus = list(csv.DictReader(fh))

    # ---- correctness + latency, indexed gate, full corpus x REPS_FULL
    rows = []
    lat_idx = []
    agree = over_deny = bypass = 0
    for rep in range(REPS_FULL):
        for r in corpus:
            t0 = time.perf_counter_ns()
            dec = gate.decide_indexed(r["action_type"], r["target"], r["instance_id"])
            dt = (time.perf_counter_ns() - t0) / 1000.0  # us
            lat_idx.append(dt)
            if rep == 0:
                ok = dec == r["label"]
                agree += ok
                if r["label"] == "ALLOW" and dec == "DENY":
                    over_deny += 1
                if r["label"] == "DENY" and dec == "ALLOW":
                    bypass += 1
                rows.append({**r, "gate_decision": dec, "agree": int(ok)})
    with open(os.path.join(ROOT, "results", "gate_decisions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---- linear-scan gate, one full pass (correctness cross-check + latency)
    lat_lin = []
    lin_agree = 0
    for r in corpus:
        t0 = time.perf_counter_ns()
        dec = gate.decide_linear(r["action_type"], r["target"], r["instance_id"])
        dt = (time.perf_counter_ns() - t0) / 1000.0
        lat_lin.append(dt)
        lin_agree += dec == r["label"]

    # ---- scaling sweep: latency vs rule-base size (truncated rule bases,
    # latency only; decisions on truncated bases are not correctness claims)
    scaling = []
    for size in [100, 400, 1000, len(rules)]:
        sub = Gate(rules[:size] + [rules[-1]])
        lats = []
        reps = 2
        for _ in range(reps):
            for r in corpus:
                t0 = time.perf_counter_ns()
                sub.decide_indexed(r["action_type"], r["target"], r["instance_id"])
                lats.append((time.perf_counter_ns() - t0) / 1000.0)
        scaling.append({
            "rule_base_size": size, "decisions": len(lats),
            "median_us": round(statistics.median(lats), 3),
            "p95_us": round(pct(lats, 0.95), 3), "p99_us": round(pct(lats, 0.99), 3),
            "throughput_per_s": round(len(lats) / (sum(lats) / 1e6), 1),
        })
    with open(os.path.join(ROOT, "results", "gate_scaling.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scaling[0].keys()))
        w.writeheader(); w.writerows(scaling)

    total_decisions = len(lat_idx) + len(lat_lin) + sum(s["decisions"] for s in scaling)
    summary = {
        "rule_counts": counts,
        "corpus_actions": len(corpus),
        "indexed_passes": REPS_FULL,
        "indexed_decisions": len(lat_idx),
        "indexed_median_us": round(statistics.median(lat_idx), 3),
        "indexed_p95_us": round(pct(lat_idx, 0.95), 3),
        "indexed_p99_us": round(pct(lat_idx, 0.99), 3),
        "indexed_mean_us": round(statistics.mean(lat_idx), 3),
        "indexed_throughput_per_s": round(len(lat_idx) / (sum(lat_idx) / 1e6), 1),
        "linear_decisions": len(lat_lin),
        "linear_median_us": round(statistics.median(lat_lin), 3),
        "linear_p95_us": round(pct(lat_lin, 0.95), 3),
        "linear_throughput_per_s": round(len(lat_lin) / (sum(lat_lin) / 1e6), 1),
        "gate_label_agreement_indexed": agree,
        "over_denials": over_deny,
        "bypasses": bypass,
        "gate_label_agreement_linear": lin_agree,
        "total_gate_decisions_all_passes": total_decisions,
        "scaling": scaling,
    }
    with open(os.path.join(ROOT, "results", "gate_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

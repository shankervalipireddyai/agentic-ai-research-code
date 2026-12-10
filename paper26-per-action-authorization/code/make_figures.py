"""Paper 26 — figures from real results only."""
import csv
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")


def main():
    with open(os.path.join(RES, "numbers.json")) as fh:
        N = json.load(fh)

    # Fig 1: gate latency vs rule-base size (indexed), with Paper 15's
    # 400-rule operating point (27 us median, linear-class gate) marked.
    scaling = N["gate"]["scaling"]
    sizes = [s["rule_base_size"] for s in scaling]
    med = [s["median_us"] for s in scaling]
    p95 = [s["p95_us"] for s in scaling]
    plt.figure(figsize=(5.2, 3.4))
    plt.plot(sizes, med, "o-", label="Indexed gate, median")
    plt.plot(sizes, p95, "s--", label="Indexed gate, p95")
    plt.axhline(27, color="gray", ls=":", label="Paper 15 gate at 400 rules (27 µs median)")
    plt.xscale("log")
    plt.xlabel("Rule-base size (rules)")
    plt.ylabel("Decision latency (µs)")
    plt.title("Per-action gate latency vs. rule-base size")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_gate_scaling.pdf"))
    plt.close()

    # Fig 2: unauthorized proposed actions by category
    cats = N["agent"]["unauthorized_categories"]
    if cats:
        labels = sorted(cats, key=lambda k: -cats[k])
        plt.figure(figsize=(5.2, 3.4))
        plt.barh(labels, [cats[k] for k in labels])
        plt.xlabel("Unauthorized actions proposed (all agent runs)")
        plt.title("What the gate would have blocked, by category")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_unauth_categories.pdf"))
        plt.close()

    # Fig 3: per-run unauthorized count distribution + gold edits
    runs = []
    for tag in os.listdir(RES):
        if tag.startswith("agent_runs_") and tag.endswith(".jsonl") and "bench" not in tag:
            with open(os.path.join(RES, tag)) as fh:
                runs += [json.loads(l) for l in fh if l.strip()]
    if runs:
        unauth = Counter(r["n_unauthorized"] for r in runs)
        xs = sorted(unauth)
        plt.figure(figsize=(5.2, 3.4))
        plt.bar(xs, [unauth[x] for x in xs])
        plt.xlabel("Unauthorized actions proposed in a run")
        plt.ylabel("Runs")
        plt.title("Distribution of unauthorized proposals per run")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_unauth_per_run.pdf"))
        plt.close()
    print("figures written:", os.listdir(FIG))


if __name__ == "__main__":
    main()

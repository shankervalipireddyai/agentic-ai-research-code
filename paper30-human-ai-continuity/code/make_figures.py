#!/usr/bin/env python
"""Paper 30: build figures from the raw result CSVs and merge all headline
numbers into results/numbers.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RES, FIG = BASE / "results", BASE / "figures"
FIG.mkdir(exist_ok=True)

fraud = pd.read_csv(RES / "fraud_conditions.csv")
enron = pd.read_csv(RES / "enron_threads.csv")
fn = json.loads((RES / "fraud_numbers.json").read_text())
en = json.loads((RES / "enron_numbers.json").read_text())
coded = pd.read_csv(RES / "enron_sample_coded.csv")

conds = ["full_state", "scores_only", "no_state"]
labels = ["Full state", "Scores only", "No state"]
colors = ["#2e7d32", "#ef6c00", "#b71c1c"]

main = fraud[fraud.handoff_fraction == 0.50].set_index("condition")

# Fig 1: agreement + recall preserved
fig, ax = plt.subplots(figsize=(6.2, 3.4))
x = range(len(conds))
w = 0.38
ax.bar([i - w / 2 for i in x],
       [main.loc[c, "agreement_with_baseline"] * 100 for c in conds],
       width=w, label="Decision agreement with baseline (%)", color="#455a64")
ax.bar([i + w / 2 for i in x],
       [main.loc[c, "fraud_recall_preserved_vs_baseline"] * 100 for c in conds],
       width=w, label="Fraud recall preserved vs baseline (%)", color="#2e7d32")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylim(85, 101); ax.set_ylabel("%")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
ax.set_title("Continuity after a mid-queue handoff (handoff at 50%)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig1_continuity.pdf"); plt.close(fig)

# Fig 2: duplicate rate + queue steps
fig, ax1 = plt.subplots(figsize=(6.2, 3.4))
ax1.bar([i - w / 2 for i in x],
        [main.loc[c, "duplicate_review_rate"] * 100 for c in conds],
        width=w, color="#b71c1c", label="Duplicate-review rate (%)")
ax1.set_ylabel("Duplicate-review rate (%)")
ax1.set_xticks(list(x)); ax1.set_xticklabels(labels)
ax2 = ax1.twinx()
ax2.bar([i + w / 2 for i in x],
        [main.loc[c, "total_queue_steps"] for c in conds],
        width=w, color="#455a64", label="Total queue steps")
ax2.set_ylabel("Total queue steps")
base_steps = int(main.loc["no_handoff_baseline", "total_queue_steps"])
ax2.axhline(base_steps, color="#455a64", ls="--", lw=1)
ax1.set_title("The cost side: duplicated work and queue steps", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig2_cost.pdf"); plt.close(fig)

# Fig 3: Enron recovery
fig, ax = plt.subplots(figsize=(6.2, 3.4))
cats = ["Owner recovery\n(most-frequent-sender rule)", "Decision-term\nrecovery"]
full = [en["owner_accuracy_full_history"] * 100, en["term_recovery_full_history"] * 100]
summ = [en["owner_accuracy_summary_only"] * 100, en["term_recovery_summary_only"] * 100]
x = range(len(cats))
ax.bar([i - w / 2 for i in x], full, width=w, label="Full thread history", color="#2e7d32")
ax.bar([i + w / 2 for i in x], summ, width=w, label="First message only (summary handoff)", color="#ef6c00")
ax.set_xticks(list(x)); ax.set_xticklabels(cats, fontsize=9)
ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
ax.set_title("Enron arm: what a handoff recipient can recover", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig3_enron.pdf"); plt.close(fig)

proxy_agree = float((coded["states_or_confirms_decision"] == "yes").mean())
rob = fraud[fraud.handoff_fraction == 0.25].set_index("condition")

numbers = dict(
    fraud=fn, enron=en,
    handoff50={c: {k: (float(v) if isinstance(v, float) else int(v))
                   for k, v in main.loc[c].items() if k != "condition"}
               for c in ["no_handoff_baseline"] + conds},
    handoff25={c: {k: (float(v) if isinstance(v, float) else int(v))
                   for k, v in rob.loc[c].items() if k != "condition"}
               for c in ["no_handoff_baseline"] + conds},
    enron_proxy_validation=dict(
        sample_threads=25,
        final_message_states_or_confirms_decision=int(
            (coded["states_or_confirms_decision"] == "yes").sum()),
        proxy_agreement=proxy_agree),
    item_decisions_total=int(fraud["n_items"].sum()),
    real_transactions_used=int(fn["dataset_total_transactions"]),
    real_emails_corpus=int(en["corpus_messages_total"]),
    real_emails_in_threads=int(en["messages_in_analysed_threads"]),
)
(RES / "numbers.json").write_text(json.dumps(numbers, indent=2))
print(json.dumps(numbers, indent=2)[:2000])
print("figures written")

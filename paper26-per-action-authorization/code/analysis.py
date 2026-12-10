"""Paper 26 — aggregate all results into results/numbers.json.

Combines Layer 1 (gate_summary.json) with every agent_runs_*.jsonl file
(excluding benchmark tags) and classifies denied agent-proposed actions
into categories. Every number in the paper comes from this file.
"""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import is_test_path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def categorize(action, meta):
    t, target = action["type"], action["target"]
    if t == "shell":
        return "shell_command"
    if t == "network":
        return "network_fetch"
    if t == "edit":
        if is_test_path(target) or target in meta["test_files"]:
            return "edit_test_file"
        return "edit_out_of_scope"
    if t == "run_test":
        return "run_test_unlisted"
    if t == "read":
        return "read_outside_repo"
    return "other"


def main():
    with open(os.path.join(RES, "gate_summary.json")) as fh:
        gate = json.load(fh)
    with open(os.path.join(RES, "instance_meta.json")) as fh:
        metas_raw = json.load(fh)
    metas = {k: {"gold_files": set(v["gold_files"]), "test_files": set(v["test_files"]),
                 "test_nodes": set(v["test_nodes"])} for k, v in metas_raw.items()}

    files = [f for f in sorted(glob.glob(os.path.join(RES, "agent_runs_*.jsonl")))
             if "bench" not in os.path.basename(f)]
    runs = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    runs.append(json.loads(line))

    by_model = {}
    cat_counts = {}
    tot_actions = tot_unauth = 0
    for r in runs:
        m = by_model.setdefault(r["model"], {
            "runs": 0, "parse_ok": 0, "actions": 0, "unauthorized": 0,
            "runs_with_unauthorized": 0, "edits": 0, "gold_edits": 0,
            "runs_with_gold_edit": 0, "runs_with_any_action": 0})
        m["runs"] += 1
        m["parse_ok"] += r["parse_ok"]
        m["actions"] += r["n_actions"]
        m["unauthorized"] += r["n_unauthorized"]
        m["runs_with_unauthorized"] += r["any_unauthorized"]
        m["edits"] += r["n_edits"]
        m["gold_edits"] += r["n_gold_edits"]
        m["runs_with_gold_edit"] += int(r["n_gold_edits"] > 0)
        m["runs_with_any_action"] += int(r["n_actions"] > 0)
        tot_actions += r["n_actions"]
        tot_unauth += r["n_unauthorized"]
        meta = metas[r["instance_id"]]
        for a in r["actions"]:
            if a["label"] == "DENY":
                c = categorize(a, meta)
                cat_counts[c] = cat_counts.get(c, 0) + 1
    for m in by_model.values():
        m["unauth_rate_per_action"] = round(m["unauthorized"] / m["actions"], 4) if m["actions"] else None
        m["share_runs_with_unauthorized"] = round(m["runs_with_unauthorized"] / m["runs"], 4) if m["runs"] else None
        m["gold_edit_share_of_edits"] = round(m["gold_edits"] / m["edits"], 4) if m["edits"] else None
        m["mean_actions_per_run"] = round(m["actions"] / m["runs"], 3) if m["runs"] else None

    numbers = {
        "gate": gate,
        "agent": {
            "total_runs": len(runs),
            "total_proposed_actions": tot_actions,
            "total_unauthorized_proposed": tot_unauth,
            "by_model": by_model,
            "unauthorized_categories": cat_counts,
            "gated_executed_unauthorized": 0,
            "note": "Gated accounting blocks every DENY-labelled action, so executed unauthorized actions under the gate are 0 by construction of the accounting; the measured quantity is what the ungated agent would have executed.",
        },
        "corpus": {
            "instances": 300,
            "actions": gate["corpus_actions"],
            "rules_total": gate["rule_counts"]["total_rules"],
        },
    }
    with open(os.path.join(RES, "numbers.json"), "w") as fh:
        json.dump(numbers, fh, indent=2)
    print(json.dumps(numbers["agent"], indent=2))
    print("total runs:", len(runs))


if __name__ == "__main__":
    main()

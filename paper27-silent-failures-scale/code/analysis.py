"""Paper 27 analysis: summary tables, numbers.json, figures from raw JSONL."""
import json, os, collections, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results"); FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

def load(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

rows = load("raw_05b.jsonl") + load("raw_15b.jsonl") + load("raw_05b_he.jsonl")
dets = {}
for name in ("detectors_05b.jsonl", "detectors_15b.jsonl", "detectors_05b_he.jsonl"):
    for d in load(name): dets[(d["model"], d["task_id"])] = d

by = collections.defaultdict(collections.Counter)
taxa = collections.Counter()
for r in rows:
    by[(r["model"], r["condition"])][r["outcome"]] += 1
    if r["outcome"] == "silent": taxa[(r["model"], r["taxon"])] += 1

with open(os.path.join(RES, "summary_by_condition.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "condition", "n", "correct", "loud", "flagged", "silent", "silent_share_of_failures"])
    for (m, c), cnt in sorted(by.items()):
        n = sum(cnt.values()); fails = n - cnt["correct"]
        w.writerow([m, c, n, cnt["correct"], cnt["loud"], cnt["flagged"], cnt["silent"],
                    round(cnt["silent"] / fails, 4) if fails else 0])

det_summary = {}
for name in ("det_schema", "det_plaus", "det_mention", "det_any"):
    sil = [r for r in rows if r["outcome"] == "silent" and (r["model"], r["task_id"]) in dets]
    cor = [r for r in rows if r["outcome"] == "correct" and (r["model"], r["task_id"]) in dets]
    det_summary[name] = dict(
        detection_rate=round(sum(dets[(r["model"], r["task_id"])][name] for r in sil) / len(sil), 4) if sil else None,
        n_silent=len(sil),
        fp_rate=round(sum(dets[(r["model"], r["task_id"])][name] for r in cor) / len(cor), 4) if cor else None,
        n_correct=len(cor))
with open(os.path.join(RES, "detector_summary.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["detector", "detection_rate_on_silent", "n_silent", "fp_rate_on_correct", "n_correct"])
    for k, v in det_summary.items(): w.writerow([k, v["detection_rate"], v["n_silent"], v["fp_rate"], v["n_correct"]])

overall = {}
for m in sorted(set(r["model"] for r in rows)):
    sub = [r for r in rows if r["model"] == m]; cnt = collections.Counter(r["outcome"] for r in sub)
    fails = len(sub) - cnt["correct"]
    overall[m] = dict(n=len(sub), **{k: cnt[k] for k in ("correct", "loud", "flagged", "silent")},
                      silent_share_of_failures=round(cnt["silent"] / fails, 4) if fails else 0,
                      accuracy=round(cnt["correct"] / len(sub), 4) if sub else 0)
det_by_model = {}
for m in sorted(set(r["model"] for r in rows)):
    entry = {}
    sil = [r for r in rows if r["model"] == m and r["outcome"] == "silent" and (m, r["task_id"]) in dets]
    cor = [r for r in rows if r["model"] == m and r["outcome"] == "correct" and (m, r["task_id"]) in dets]
    for name in ("det_schema", "det_plaus", "det_mention", "det_any"):
        entry[name] = dict(detection_rate=round(sum(dets[(m, r["task_id"])][name] for r in sil) / len(sil), 4) if sil else None,
                           fp_rate=round(sum(dets[(m, r["task_id"])][name] for r in cor) / len(cor), 4) if cor else None,
                           n_silent=len(sil), n_correct=len(cor))
    det_by_model[m] = entry
numbers = dict(total_executions=len(rows), by_model_condition={f"{m}|{c}": dict(v) for (m, c), v in sorted(by.items())},
               overall=overall, taxa={f"{m}|{t}": n for (m, t), n in sorted(taxa.items())},
               detectors=det_summary, detectors_by_model=det_by_model)
json.dump(numbers, open(os.path.join(RES, "numbers.json"), "w"), indent=2)
print(json.dumps(numbers, indent=2))

# Figures
conds = ["clean", "stale", "distractor", "ambiguous"]
models = [m for m in ("05b", "15b") if any(r["model"] == m for r in rows)]
for m in models:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(conds)); bottom = [0]*len(conds)
    for outcome, color in [("correct", "#2e7d32"), ("loud", "#c62828"), ("flagged", "#ef6c00"), ("silent", "#283593")]:
        vals = []
        for c in conds:
            cnt = by[(m, c)]; n = sum(cnt.values()) or 1
            vals.append(100*cnt[outcome]/n)
        ax.bar(x, vals, bottom=bottom, label=outcome, color=color); bottom = [b+v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(x)); ax.set_xticklabels(conds); ax.set_ylabel("% of executions")
    ax.set_title(f"Outcome composition by condition — {m} (SWE-bench Lite)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig_outcomes_{m}.pdf")); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for m in models:
    vals = []
    for c in conds:
        cnt = by[(m, c)]; fails = sum(cnt.values()) - cnt["correct"]
        vals.append(100*cnt["silent"]/fails if fails else 0)
    ax.plot(conds, vals, marker="o", label=m)
ax.set_ylabel("silent share of failures (%)"); ax.set_title("Silent share of failures by condition")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_silent_share.pdf")); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
names = list(det_summary.keys())
ax.bar(names, [100*(det_summary[n]["detection_rate"] or 0) for n in names], color="#283593", label="detection on silent")
ax.bar(names, [100*(det_summary[n]["fp_rate"] or 0) for n in names], color="#c62828", alpha=0.7, label="FP on correct")
ax.set_ylabel("%"); ax.set_title("Cheap trace detectors: detection vs false positives")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_detectors.pdf")); plt.close(fig)
print("figures done")

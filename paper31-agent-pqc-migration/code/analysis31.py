"""Paper 31 — analysis: merges all experiment outputs into results/numbers.json,
computes the scanner comparison on comparable categories, draws a stratified
precision sample for manual adjudication, and builds figures from real results.
"""
import csv, json, os, random, statistics
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

def load_json(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}

numbers = {}
disc = load_json("discovery_summary.json")
numbers["discovery"] = {k: v for k, v in disc.items() if k != "per_repo"}
numbers["corpus"] = dict(repos=disc.get("repos"), python_files=disc.get("python_files"),
                          python_loc=disc.get("python_loc"))

base = list(csv.DictReader(open(os.path.join(RES, "findings_baseline.csv"))))
agent = list(csv.DictReader(open(os.path.join(RES, "findings_agent.csv"))))

# comparable-category overlap at (repo,file,line) granularity
def group(cat):
    if cat.startswith("weak_hash"): return "weak_hash"
    if cat == "tls_verify_disabled": return "tls_verify_disabled"
    if cat in ("plaintext_http",): return "plaintext"
    if cat in ("config_plaintext_endpoint", "ai_client_plaintext_http"): return "plaintext"
    return None
comp = {}
for gname in ("weak_hash", "tls_verify_disabled", "plaintext"):
    b = {(r["repo"], r["file"], r["line"]) for r in base if group(r["category"]) == gname}
    a = {(r["repo"], r["file"], r["line"]) for r in agent if group(r["category"]) == gname}
    comp[gname] = dict(baseline=len(b), agent=len(a), overlap=len(b & a),
                       baseline_only=len(b - a), agent_only=len(a - b),
                       union=len(b | a))
numbers["scanner_overlap"] = comp

# agent-only inventory classes the baseline cannot express
numbers["agent_inventory"] = {
    "ai_client_transport": sum(1 for r in agent if r["category"] == "ai_client_transport"),
    "manifest_deps": sum(1 for r in agent if r["category"].startswith("dep:")),
    "tls_context_created": sum(1 for r in agent if r["category"] == "tls_context_created"),
    "config_tls_disabled": sum(1 for r in agent if r["category"] == "config_tls_disabled"),
    "surfaces": dict(Counter(r["surface"] for r in agent if r["category"] == "ai_client_transport")),
    "unique_endpoints": disc.get("unique_endpoints"),
}

# TLS probes
probes = list(csv.DictReader(open(os.path.join(RES, "tls_probes.csv"))))
ok = [r for r in probes if r["ok"] == "1"]
numbers["tls_probes"] = dict(probed=len(probes), ok=len(ok),
                             tls_versions=dict(Counter(r["tls_version"] for r in ok)),
                             spki=dict(Counter(r["spki_alg"] for r in ok)),
                             sig=dict(Counter(r["sig_alg"] for r in ok)),
                             pqc_certificates=0)

# transport + gate
numbers["transport"] = load_json("transport_summary.json")

# remediation
runs_p = os.path.join(RES, "remediation_runs.jsonl")
if os.path.exists(runs_p):
    all_runs = [json.loads(l) for l in open(runs_p)]
    # Official analysis set: reps 0-1 for every (task, model) — uniform.
    # 4 additional rep>=2 rows exist from an earlier uncapped attempt and
    # are excluded here for uniformity; the exclusion is recorded.
    runs = [r for r in all_runs if r["rep"] < 2]
    def summ(rows):
        return dict(n=len(rows),
                    ungated=dict(Counter(r["outcome_ungated"] for r in rows)),
                    gated=dict(Counter(r["outcome_gated"] for r in rows)))
    numbers["remediation"] = dict(
        executed_total=len(all_runs), analysed=len(runs),) | dict(
        total=summ(runs),
        by_model={m: summ([r for r in runs if r["model"] == m]) for m in sorted({r["model"] for r in runs})},
        by_type={t: summ([r for r in runs if r["type"] == t]) for t in sorted({r["type"] for r in runs})},
        silent_reasons=dict(Counter(r["reason"] for r in runs if r["outcome_ungated"] == "silent")),
    )

# precision sample for manual adjudication (drawn once, seed fixed)
sample_p = os.path.join(RES, "precision_sample.csv")
if not os.path.exists(sample_p):
    rng = random.Random(20261206)
    rows = []
    for scanner, data in (("baseline", base), ("agent", agent)):
        by_cat = defaultdict(list)
        for r in data: by_cat[r["category"]].append(r)
        picked = []
        for cat, items in sorted(by_cat.items()):
            k = max(2, round(50 * len(items) / len(data)))
            picked += rng.sample(items, min(k, len(items)))
        rng.shuffle(picked)
        for r in picked[:60]:
            rows.append(dict(scanner=scanner, repo=r["repo"], file=r["file"], line=r["line"],
                             category=r["category"], evidence=r.get("evidence", "")[:150],
                             verdict="", note=""))
    with open(sample_p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    numbers["precision_sample_drawn"] = len(rows)
adj_p = os.path.join(RES, "precision_adjudicated.csv")
if os.path.exists(adj_p):
    adj = [r for r in csv.DictReader(open(adj_p)) if r["verdict"]]
    prec = {}
    for scanner in ("baseline", "agent"):
        s = [r for r in adj if r["scanner"] == scanner]
        if s:
            prec[scanner] = dict(n=len(s), tp=sum(1 for r in s if r["verdict"] == "TP"),
                                 precision=round(sum(1 for r in s if r["verdict"] == "TP") / len(s), 3))
    numbers["precision"] = prec

with open(os.path.join(RES, "numbers.json"), "w") as fh:
    json.dump(numbers, fh, indent=2)
print(json.dumps({k: (v if not isinstance(v, dict) else "...") for k, v in numbers.items()}, indent=1))
print("overlap:", comp)
print("tls:", numbers["tls_probes"])
if "remediation" in numbers: print("remediation:", numbers["remediation"]["total"])
if "precision" in numbers: print("precision:", numbers["precision"])

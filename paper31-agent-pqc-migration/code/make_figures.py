"""Paper 31 — figures from results/numbers.json and the transport CSVs only."""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
N = json.load(open(os.path.join(RES, "numbers.json")))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=150)
    plt.close(fig)

# F1 scanner findings by comparable group
comp = N["scanner_overlap"]
groups = list(comp.keys())
fig, ax = plt.subplots(figsize=(6.2, 3.4))
x = range(len(groups)); w = 0.38
ax.bar([i - w / 2 for i in x], [comp[g]["baseline"] for g in groups], w, label="Baseline (line regex)")
ax.bar([i + w / 2 for i in x], [comp[g]["agent"] for g in groups], w, label="Discovery pipeline (AST/config)")
ax.set_yscale("log"); ax.set_ylabel("findings (log scale)")
ax.set_xticks(list(x)); ax.set_xticklabels(["weak hash", "TLS verify disabled", "plaintext endpoint"])
ax.legend(fontsize=8); ax.set_title("Findings on comparable categories, 24 real repositories")
save(fig, "fig1_scanner_comparison")

# F2 agent transport inventory by surface
surf = N["agent_inventory"]["surfaces"]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
items = sorted(surf.items(), key=lambda kv: -kv[1])
ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items])
ax.invert_yaxis(); ax.set_xlabel("AI client transport constructions inventoried")
ax.set_title("The AI-CBOM: transport surfaces the regex baseline cannot express")
save(fig, "fig2_surfaces")

# F3 signature overhead by dimension
dims = N["transport"]["dims"]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
xs = [int(d) for d in dims]
for scheme in ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87", "Ed25519"):
    ax.plot(xs, [dims[str(d)][scheme]["overhead_pct"] for d in xs], marker="o", label=scheme)
ax.set_xlabel("vector dimension (fp32)"); ax.set_ylabel("signature bytes as % of vector bytes")
ax.legend(fontsize=8); ax.set_title("Per-record signing overhead: signature size vs vector size")
save(fig, "fig3_sig_overhead")

# F4 remediation outcomes (if present)
if "remediation" in N:
    tot = N["remediation"]["total"]
    cats = ["verifiable", "silent", "loud", "flagged"]
    ung = [tot["ungated"].get(c, 0) for c in cats]
    gat = [tot["gated"].get(c, 0) if c != "silent" else tot["gated"].get("blocked", 0) for c in cats]
    labels = ["verifiable", "silent (ungated) /\nblocked (gated)", "loud", "flagged"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = range(len(cats)); w = 0.38
    ax.bar([i - w / 2 for i in x], ung, w, label="Ungated")
    ax.bar([i + w / 2 for i in x], gat, w, label="Gated")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("executions"); ax.legend(fontsize=8)
    ax.set_title("Remediation outcomes: the gate converts silent failures into blocks")
    save(fig, "fig4_remediation")
print("figures done")

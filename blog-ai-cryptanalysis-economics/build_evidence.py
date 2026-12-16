"""
Evidence figures for: AI Didn't Break Encryption. It Broke the Economics of Attack.
Every number plotted here is taken verbatim from a cited public report (see evidence.csv).
No experiments, no synthetic benchmarks, no invented results.
Sources: Cisco Outshift (11 Dec 2026), Anthropic (28 Jul 2026), NIST IR 8547 (27 Oct 2026),
Fortune (Dec 2026, SEC filings analysis), Reuters (Oct & Dec 2026), AP/NBC via Yahoo (Dec 2026).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import csv, os

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold"})

# --- Fig 1: Timeline of verified / reported events ---
events = [
    ("2013", "Best attack on 7-round\nAES-128 set (Derbez et al.)"),
    ("Jul 2026", "AI recovers HAWK-256 signing-\nequivalent keys in hours;\n7-round AES attack improved"),
    ("21 Oct 2026", "EU gov sites offline after\nAI-found PHP vulnerabilities"),
    ("Oct 2026", "Reuters: 1 hacker + AI agents\ncompromise 100+ company sites"),
    ("27 Oct 2026", "NIST IR 8547 final: deprecate\nRSA-2048 / P-256 after 2030"),
    ("Dec 2026", "Fortune: 12+ public firms in\nAI-fuelled wave (SEC filings)"),
    ("Dec 2026", "Undisclosed AI-found flaw in\ndeployed crypto disclosed to US agencies"),
    ("15 Mar 2027", "Chrome/Edge plan to stop trusting\nP-256 CA keys (announced)"),
    ("2035", "NIST: quantum-vulnerable\npublic-key algorithms disallowed"),
]
fig, ax = plt.subplots(figsize=(10, 5.2))
ys = list(range(len(events)))[::-1]
for y, (d, label) in zip(ys, events):
    ax.plot([0, 0], [y, y], marker="o", markersize=9, color="#1f6feb")
    ax.text(0.25, y, f"{d}  —  {label}", va="center", fontsize=10)
ax.set_xlim(-0.4, 10); ax.set_ylim(-0.7, len(events)-0.3)
ax.axis("off")
ax.set_title("Figure 1 — Timeline: AI cryptanalysis and AI-agent breaches, 2013–2035 (reported events)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_timeline.png", dpi=200); plt.close()

# --- Fig 2: Defender strain (reported numbers only) ---
labels = ["Public firms in Dec wave\n(Fortune, filings)", "Company sites hit by\n1 agent-assisted hacker (Reuters)",
          "US states' unemployment\nsystems attacked (AP)", "IR firms surveyed\nreporting surge (Reuters)"]
vals = [12, 100, 17, 16]
fig, ax = plt.subplots(figsize=(9, 4.6))
bars = ax.bar(labels, vals, color=["#b42318","#1f6feb","#7a5af8","#027a48"])
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+2, str(v), ha="center", fontweight="bold")
ax.set_ylabel("Count (as reported)")
ax.set_title("Figure 2 — Scale of the late-2026 AI-linked wave (counts as reported by each source)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_breach_scale.png", dpi=200); plt.close()

# --- Fig 3: Breach growth reported by IR firms ---
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(["Low end of reported\nYoY breach increase", "High end of reported\nYoY breach increase"], [30, 100], color=["#f79009","#b42318"], width=0.5)
for i, v in enumerate([30, 100]): ax.text(i, v+3, f"+{v}%", ha="center", fontweight="bold", fontsize=13)
ax.set_ylabel("% year over year")
ax.set_title("Figure 3 — Breaches up 30% to 100% YoY (Reuters survey of 16 IR / tech / insurance firms)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_breach_growth.png", dpi=200); plt.close()

# --- Fig 4: Architecture — how it works (merged crypto + agent inventory, per-action gate, proxy) ---
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.axis("off")
def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="#333", lw=1.2))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=9.5)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=14, lw=1.4, color="#333"))
box(0.2, 3.4, 2.4, 1.5, "AI INFRASTRUCTURE\nVector stores - RAG\nModel APIs - Agent calls", "#eaf1fe")
box(3.2, 3.4, 2.6, 1.5, "AUTONOMOUS\nCRYPTO-DISCOVERY\nAlgorithms - Keys - Certs\nLibraries - Protocols (CBOM)", "#fef0c7")
box(6.4, 3.4, 2.6, 1.5, "PER-ACTION GATE\nRisk-calibrated approval\nShort-lived credentials\nVerifiable audit record", "#d3f8df")
box(9.6, 3.4, 2.2, 1.5, "PROTECTED\nSERVICES\nHybrid X25519 +\nML-KEM transport", "#eaf1fe")
box(3.2, 0.7, 2.6, 1.5, "LEGACY ENDPOINTS\nCannot run PQC today", "#fde8e8")
box(6.4, 0.7, 2.6, 1.5, "TRANSPARENT PROXY\nRuns PQC for legacy clients\nor splits key material\nacross independent paths", "#e0eaff")
arrow(2.6, 4.15, 3.2, 4.15); arrow(5.8, 4.15, 6.4, 4.15); arrow(9.0, 4.15, 9.6, 4.15)
arrow(4.5, 3.4, 4.5, 2.2); arrow(5.8, 1.45, 6.4, 1.45); arrow(7.7, 2.2, 7.7, 3.4)
ax.set_xlim(0, 12); ax.set_ylim(0, 5.6)
ax.set_title("Figure 4 — How it works: one inventory (crypto + agents), per-action gate, proxy for legacy", fontsize=12)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_architecture.png", dpi=200); plt.close()

print("figures written:", sorted(os.listdir(OUT)))

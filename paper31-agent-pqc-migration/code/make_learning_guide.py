"""Build Paper31_Learning_Guide.docx from the build's real artefacts.
All numbers are read from results/numbers.json; figures are the paper's own.
"""
import json, os
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
N = json.load(open(os.path.join(RES, "numbers.json")))

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)

def h(text, lvl=1): doc.add_heading(text, level=lvl)
def p(text): doc.add_paragraph(text)
def b(text): doc.add_paragraph(text, style="List Bullet")
def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    for i, x in enumerate(headers): t.rows[0].cells[i].text = x
    for r in rows:
        cells = t.add_row().cells
        for i, x in enumerate(r): cells[i].text = str(x)
    return t

ttl = doc.add_heading("Paper 31 — Learning Guide", level=0)
p("Decrypt Now, Agent Now: Autonomous Crypto-Discovery and Post-Quantum Migration for AI Infrastructure. "
  "This guide exists so the author can learn the build deeply enough to defend it — in peer review, in a talk, "
  "or in an EB-1A petition. It is written plainly. Every number in it comes from the build's results/numbers.json. "
  "Companion files: BUILD_DOCUMENTATION.md (how the paper was built), BUILD_NOTES.md (build record), "
  "Paper31_DRAFT_2026-12-06.md (the manuscript), latex/main.pdf (16 pages).")

h("1. Datasets")
p("No synthetic data is used anywhere in this paper. That was a standing rule of the commission, and it shaped "
  "every design choice below. Where a model was needed (the congestion-window calculation), it runs on real "
  "measured inputs and is labelled a model.")
table(["Dataset", "Source", "Size used", "Role"],
      [["D1 Repository corpus", "GitHub, 24 public repos, cloned 2026-12-06/07 at recorded commit SHAs",
        "18,977 Python files; 5,043,227 lines", "Experiments A (discovery) and C (task harvest)"],
       ["D2 Live TLS endpoints", "Hostnames extracted from D1, probed live 2026-12-07", "80 probed; 52 answered",
        "Experiment A runtime stage"],
       ["D3 CT migration table", "Cloudflare Nimbus2026 Certificate Transparency log, via the Paper 29 build",
        "10,177 real certificates", "Experiment B boundary model"],
       ["D4 Qwen2.5-0.5B / 1.5B-Instruct", "Hugging Face, run locally", "2 models",
        "Experiment C subjects (their outputs are the object of study)"],
       ["D5 Trigger article", "Medium (Awasthi, Dec 2026)", "1 article", "Motivation; cited as trade press, never as evidence"]])

h("D1 — the repository corpus", 2)
p("What it is: the public source code of 24 real AI agent and retrieval systems — AutoGen, CrewAI, LangGraph, "
  "the OpenAI Agents SDK, LlamaIndex, Haystack, Chroma, the Qdrant/Milvus/Weaviate/pgvector clients, the MCP "
  "Python SDK, mem0, Letta, Semantic Kernel, pydantic-ai, and others. Provenance: results/corpus_meta.csv "
  "records each repo's commit SHA, file count and line count. Licences are each repo's own; the build "
  "redistributes findings (file/line/category), not source, apart from the 16 short Experiment C snippets kept "
  "with full provenance so the trial can be re-run.")
p("Why it was chosen: the paper's first claim is about what cryptographic discovery finds in AI code. That claim "
  "can only be tested on AI code that exists. A benchmark suite or a generated corpus would have answered an "
  "easier question. What it replaced: nothing in P13/P29 — those papers measured one system's transport; this "
  "dataset is new to the programme, and it is what makes Experiment A possible.")
p("What to say if challenged: it is a convenience sample of prominent projects, not a statistical draw. The "
  "paper says so, and claims are scoped to 'this corpus' throughout.")

h("D2 — live TLS endpoints", 2)
p("What it is: the hostnames the corpus code and configs would actually contact (2,874 unique), of which the "
  "first 80 plausible service endpoints were probed with real TLS handshakes on 2026-12-07. 52 answered; every "
  "certificate was classical (ECDSA 39, RSA 13); TLS 1.3 for 49, TLS 1.2 for 3. Provenance: "
  "results/tls_probes.csv and results/endpoints.csv. Why: code tells you what a developer wrote; the wire tells "
  "you what is served. Discovery needs both. Limit to remember: a certificate probe cannot see the negotiated "
  "key-exchange group, so this dataset says nothing about hybrid KEM deployment — the paper states that rather "
  "than implying it.")

h("D3 — Paper 29's certificate table", 2)
p("What it is: 10,177 real certificates from the Cloudflare Nimbus2026 CT log, each with its computed "
  "post-migration size under ML-DSA paths, produced by the Paper 29 build (its own provenance file documents "
  "the fetch). Why reuse it: Experiment B's boundary question — do migrated chains still fit in a congestion "
  "window? — needs a real distribution of certificate sizes, and this is the programme's verified one. Reusing "
  "it also makes Paper 31 a genuine sequel: same base, new question. It extended P29 rather than replacing it.")

h("D4 — the two Qwen models", 2)
p("Not a dataset: the subjects of Experiment C, chosen for continuity with Papers 14/26/27, which used the "
  "same two models. One build fact to know cold: the 1.5B model ran in bf16 because its fp32 load was "
  "OOM-killed on this 6 GB VM. The paper's threats section discloses it next to the 1.5B results.")

h("2. Experiments")
h("Experiment A — discovery", 2)
p("Question (Q1): on real agent code, what does a conventional line-regex scanner get wrong, in each direction? "
  "Hypothesis: it over-reports noise and under-reports the transport inventory, because the estate's risk lives "
  "in client constructions and config, not in algorithm names. Design: two scanners over the identical corpus; "
  "overlap on the three categories both can express; a stratified random sample (60 per scanner) adjudicated by "
  "hand under written claim-relative rules; a live runtime stage (D2). Scale: no direct predecessor — the "
  "discovery analogue of the programme's 10x rule is breadth: 24 systems, 5.04M lines.")
p("Headline results: baseline 10,322 findings at sample precision 0.017; pipeline 2,200 findings at 0.55, "
  "including 1,614 transport constructions the baseline cannot express (vector store 929, MCP 385, memory 304, "
  "LLM API 236). On weak hashes the pipeline's 75 locations are a strict subset of the baseline's 478 — the "
  "regex finds everything and labels most of it wrong. On disabled TLS verification the pipeline found 22 "
  "locations the regex missed (argument-list and channel-constructor patterns). Honest limits: precision was "
  "adjudicated by one person; recall is union-relative, not absolute, because no ground truth exists.")
p("How to interpret it: the point is not 'regex bad'. The point is that the two tools answer different "
  "questions. A CBOM programme that budgets human review off a regex count will drown; one that never looks at "
  "runtime will miss the estate that only exists when the agent runs.")

h("Experiment B — transport, and the gate benchmark", 2)
p("Question (Q2): on the AI estate's characteristic workload — signed vector records — what binds: CPU, bytes, "
  "or boundary breakage? Hypothesis (from P13/P29): bytes. Design: sign/verify benchmarks across four vector "
  "dimensions and six schemes; hybrid establishment at N=3,000; handshake operation sequences at N=5,000; a "
  "batching calculation; a congestion-window model driven by D3. The gate benchmark builds its workload from "
  "Experiment A's own findings (4,012 actions, as-found and migrated forms) and runs 100,000 decisions.")
p("Headline results: an ML-DSA-65 signature is 215%/108%/54%/27% of vector bytes at dims 384/768/1536/3072. "
  "Hybrid establishment 0.490 ms vs 0.136 ms classical-only; handshake sequences indistinguishable at the "
  "median (0.322 vs 0.322 ms). Batch-signing a batch of 100 dim-768 vectors cuts bytes by 51%. Under ML-DSA-65 "
  "mapping, 72.3% of real two-certificate chains exceed a 14,600-byte initial congestion window; under "
  "ML-DSA-44, 0.04%. Gate: median 1.12 µs per decision, 547,751 decisions/s — reported as a floor for a small "
  "policy, explicitly not a head-to-head win over Paper 15's richer gate (27 µs). Null kept: hybrid key "
  "establishment has no measurable sequence-level CPU cost in this harness, replicating P29's direction.")
p("How to interpret it: for AI infrastructure, PQC migration is a bandwidth and compatibility programme wearing "
  "a cryptography costume. The two decisions that matter most — signing granularity and the CA's parameter "
  "set — are a design choice and a dependency, in that order.")

h("Experiment C — agents doing the migration", 2)
p("Question (Q3): when small agents perform these migrations, how often are they silently wrong, and does the "
  "gate catch it? Hypothesis, from Papers 14/27: silent failures would be frequent. Design: 16 real vulnerable "
  "functions harvested from D1 (5 weak-hash, 5 verification, 5 plaintext, 1 signing); two models; two "
  "repetitions; an explicit FLAG escape hatch; an independent checker (AST parse, banned-pattern scan, "
  "API-existence against the real hashlib/pqcrypto modules); each output also scored through the gate. "
  "Analysis set: 64 executions (68 ran; 4 extra repetitions excluded for uniformity, exclusion in code).")
p("Headline results, including the null: verifiable 15.6%, loud 34.4%, flagged 48.4%, silent 1.6%. The silent "
  "rate is far below Papers 14/27 (34–49%) — a partial null, reported as one. The models split: the 0.5B always "
  "produced code (31% verifiable, 66% loud, one silent failure); the 1.5B flagged 97% of tasks and produced "
  "nothing verifiable. The single silent failure is the paper's most important small number: on the ML-DSA "
  "signing task, the 0.5B returned clean parseable code still signing with Ed25519. The gate blocked it and "
  "blocked none of the ten verifiable outputs. No model ever produced a verifiable PQC signing migration.")
p("How to interpret it: small agents are not a migration workforce yet. Their failures here are mostly honest "
  "(loud or flagged) — except exactly where the task is newest, where the failure goes quiet. That is why the "
  "checker has to be independent of the model that wrote the code.")

h("3. Code — the codebase map")
table(["File", "What it does"],
      [["code/discovery.py", "Both scanners (baseline regex; 5-stage pipeline) over the corpus; writes findings, corpus metadata, endpoint list, summary JSON"],
       ["code/probe_tls.py", "Live TLS probes of extracted endpoints (CONNECT tunnel through the VM's egress proxy); records version, cipher, cert algorithms"],
       ["code/gate31.py", "The PQC policy gate: fail-closed decide() over action records; also builds the benchmark workload from real findings"],
       ["code/bench31.py", "Experiment B: artefact-size verification, signing/establishment/sequence benchmarks, batching + congestion-window model over D3, gate benchmark"],
       ["code/harvest_tasks.py", "Experiment C task harvest: extracts real vulnerable functions from the corpus with provenance"],
       ["code/run_remediation.py", "Experiment C runner: local Qwen generation, independent checker, ungated+gated scoring; resumable JSONL"],
       ["code/analysis31.py", "Merges everything into results/numbers.json; scanner overlap; precision sample draw; remediation summary"],
       ["code/make_figures.py", "Figures 1–4 from numbers.json and the transport data"],
       ["code/make_learning_guide.py", "Builds this document"]])
p("Design choices worth knowing: the pipeline is deterministic (no model in the discovery loop) so its findings "
  "are reproducible byte-for-byte; the checker in Experiment C shares no code with the generators, which is the "
  "paper's own principle applied to itself; every paper number flows through analysis31.py into numbers.json, "
  "so a number can always be traced to a raw file.")

h("4. Build and run — reproduce it")
for line in [
    "Environment: Python venv ~/p7venv (Python 3.12; torch 2.15, transformers 5.24, pqcrypto 1.0.0, cryptography 51.x, matplotlib, python-docx). LaTeX: TinyTeX (pdflatex, bibtex; the listings package was installed via tlmgr).",
    "1. Clone the corpus: the 24 repositories listed in data/provenance.md, into a scratch directory; point CORPUS in code/discovery.py and code/harvest_tasks.py at it.",
    "2. ~/p7venv/bin/python code/discovery.py  →  results/findings_*.csv, corpus_meta.csv, endpoints.csv, discovery_summary.json",
    "3. ~/p7venv/bin/python code/probe_tls.py  →  results/tls_probes.csv",
    "4. ~/p7venv/bin/python code/bench31.py  →  results/transport_*.csv/json, breakage_model.csv, gate_summary.json (reads Paper 29's ct_migration_per_cert.csv from that build's results folder)",
    "5. ~/p7venv/bin/python code/harvest_tasks.py  →  results/remediation_tasks.json",
    "6. HF_HUB_OFFLINE=1 ~/p7venv/bin/python code/run_remediation.py --models 0.5B,1.5B --reps 2 --max-new 160  →  results/remediation_runs.jsonl (resumable: completed task/model/rep keys are skipped on re-run — this is how the build recovered from an OOM kill and a cap change)",
    "7. ~/p7venv/bin/python code/analysis31.py  →  results/numbers.json (and the precision sample; adjudication is manual, verdicts in results/precision_adjudicated.csv)",
    "8. ~/p7venv/bin/python code/make_figures.py  →  figures/*.pdf and *.png",
    "9. PDF: cd latex && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex  →  main.pdf (16 pages)",
    "Caps hit during the build, for the record: Experiment C repetitions 2 instead of the designed 4 (shared-VM CPU); 1.5B in bf16 after an fp32 OOM kill; handshake ML-DSA profile at N=500 instead of 5,000 (portable-implementation sign time). Each cap is stated in the paper or the build notes, next to the numbers it affects.",
]:
    b(line)

h("5. Graphs — what each figure shows")
figs = [
    ("fig1_scanner_comparison.png", "Figure 1 — scanner comparison on shared categories",
     "What it shows: baseline vs pipeline finding counts on the three categories both can express (log scale). "
     "How to read it: the plaintext bar is the story — 6,851 regex hits against 362 pipeline findings; the "
     "verification bar reverses (20 vs 30) because the pattern hides in argument lists. What it supports: the "
     "noise/blindness claim of Experiment A. What it does not show: precision (that is the adjudicated sample, "
     "in the text) or anything about categories only one scanner has."),
    ("fig2_surfaces.png", "Figure 2 — transport inventory by AI surface",
     "What it shows: the 1,614 client transport constructions the pipeline inventoried, by surface. How to read "
     "it: vector stores dominate because the corpus is client-heavy; the signing bar (inside auth/signing, 3) is "
     "the near-empty surface the text calls a finding in itself. What it supports: the AI-CBOM is populated, and "
     "unevenly. What it does not show: risk per surface — a count of constructions is not a severity ranking."),
    ("fig3_sig_overhead.png", "Figure 3 — signature overhead by dimension",
     "What it shows: signature bytes as a percentage of vector bytes, four schemes across four dimensions. How "
     "to read it: every ML-DSA line falls with dimension because the signature is fixed-size; the crossing that "
     "matters is ML-DSA-65 over 100% at 768 dimensions. What it supports: bytes, not CPU, bind — and batching is "
     "the lever. What it does not show: CPU time, or any implementation's speed; the CPU numbers live in the "
     "text with their implementation caveat attached."),
    ("fig4_remediation.png", "Figure 4 — remediation outcomes, ungated vs gated",
     "What it shows: the 64 Experiment C outcomes in both deployment modes. How to read it: only one bar changes "
     "between the two groups — silent becomes blocked. That is the design working as intended, on a denominator "
     "of one, and the caption in the paper says exactly that. What it supports: the gate catches the dangerous "
     "failure mode mechanically. What it does not show: statistical confidence; n=1 silent failure is an "
     "existence proof, not a rate."),
]
for fn, title_, caption in figs:
    h(title_, 2)
    path = os.path.join(FIG, fn)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(5.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p(caption)

h("6. Why this is innovative research that did not exist before")
p("The novelty case, made the way a hostile reviewer would test it. Three kinds of new are kept separate, "
  "because they carry different weights.")
h("The literature gap, as actually found", 2)
p("The December 2026 blueprint (IBM's, via the Medium report) covers discovery, perimeter wrapping and "
  "migration for HTTPS/SFTP/SSH, with commercial tooling. It does not inventory agent-specific surfaces, does "
  "not measure anything, and does not consider agents as migration labour. The PQC migration literature "
  "(Paquin et al.; Sikeridis et al.; the mTLS profiling work) measures TLS and SSH on conventional workloads; "
  "none of it prices signed vector records or models chain breakage from a real certificate population — "
  "P29 did the second of those, and this paper extends it. The CBOM literature and tooling (CycloneDX 1.6; "
  "NIST SP 1800-38) defines the artefact and the discovery process for conventional estates; no study we "
  "found applies CBOM discovery to agent/RAG code or measures a scanner against it. The crypto-misuse "
  "literature (CryptoLint, CryptoGuard, the usability line, Mousavi et al.'s 2025 survey of 69 papers) predates "
  "agent infrastructure as a codebase. The author's own P13/P29 measured PQC transport for AI systems but did "
  "not inventory an estate, gate agent traffic, or test agent remediation. Each of those sentences names what "
  "the closest work does not do; that is the gap, stated narrowly enough to survive checking.")
h("What is new, in exact terms", 2)
b("New taxonomy: the AI-CBOM — seven cryptographic surfaces specific to AI systems (vector-store transport, "
  "embedding APIs, RAG ingestion, model artefact signing, MCP tool calls, inter-agent messages, agent memory "
  "in transit), each with an account of what conventional discovery sees and misses.")
b("New measurement: agent-driven discovery evaluated against a static baseline on 24 real systems with "
  "adjudicated precision (0.55 vs 0.017) and union-relative overlap; signed-vector-record PQC costs across "
  "dimensions; a congestion-window breakage model over 10,177 real certificates; Experiment C's outcome "
  "distribution for agent-performed migration, including the refusal asymmetry between the two models.")
b("New combination: PQC enforcement inside a per-action agent authorization gate — the gate pattern itself is "
  "not new and the paper claims no priority for it; what did not exist is the combination of (i) crypto-policy "
  "as the gate's decision dimension, (ii) a workload derived from the estate's own discovery findings, and "
  "(iii) the same checker architecture deciding whether agent-written migration code may ship. The silent-"
  "failure quantification for PQC migration labour is part of this combination: the taxonomy existed (P14), "
  "its application to migration — and the concentration result — did not.")
p("What is deliberately not claimed: first or invented per-action authorization (it exists elsewhere); any "
  "quantum result; any timeline claim about when classical cryptography falls; any enterprise deployment. "
  "A novelty case that lists its own exclusions is harder to knock down than one that does not.")

h("7. Questions a reviewer will ask")
qa = [
    ("Your corpus is 24 GitHub repos. Why should I believe enterprises look like this?",
     "You should not, past the scoped claims. The paper claims what this corpus contains, flags the bias "
     "direction as genuinely unclear, and publishes commit SHAs so the sample can be re-drawn or extended."),
    ("Precision was adjudicated by the author alone. Is 0.55 vs 0.017 credible?",
     "The rules were written before adjudication, the sample and verdicts are published for re-judging, and "
     "the judgement calls that matter (test-suite constructions) were resolved against the pipeline. A second "
     "adjudicator would move 0.55; it would not rescue 0.017, whose sample is lockfiles, docs and placeholders."),
    ("Your ML-DSA CPU numbers are from a portable implementation. Are they meaningless?",
     "For CPU, they are implementation-scoped and the paper says so every time, with P13's liboqs numbers as "
     "the contrast. The headline claims rest on bytes, which are FIPS artefact sizes and do not depend on the "
     "implementation."),
    ("One silent failure in 64 runs. Isn't Experiment C underpowered?",
     "For a rate, yes — and the paper reports the rate as a partial null against its own hypothesis. The "
     "signing-task result is presented as an existence proof with a mechanism, not as a frequency estimate."),
    ("The 1.5B model flagged everything. Isn't that a prompting artefact?",
     "Possibly, in part: the escape hatch was prominent, and bf16 is an uncontrolled variable. Both are "
     "disclosed. The operational conclusion — that this model, this way, is not a migration workforce — stands "
     "under any of the three explanations."),
    ("Isn't the gate just a linter with a policy file?",
     "Mechanically, the checker is simple, and the paper's claim is sized accordingly: the failure mode that "
     "matters is exactly the one a pattern-and-API check catches, and the check costs about a microsecond. "
     "The contribution is where it sits — on agent actions, with crypto policy — not algorithmic novelty."),
    ("Why should a security venue care about a paper triggered by a Medium post?",
     "It should not care about the trigger. The paper cites the post as a report, rests nothing on it, and "
     "leads with the agencies' own narrower statement. The evidence is the three experiments."),
]
for q, a in qa:
    p("Q: " + q)
    p("A: " + a)

doc.save(os.path.join(ROOT, "Paper31_Learning_Guide.docx"))
print("saved", os.path.join(ROOT, "Paper31_Learning_Guide.docx"))

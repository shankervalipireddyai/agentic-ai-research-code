# Paper 31 — Autonomous Crypto-Discovery & PQC Migration for AI Infrastructure

Code: `discovery.py` (structure-aware scanner), `probe_tls.py` (live endpoint probing), `bench31.py` (handshake/signature benchmarks), `gate31.py` (fail-closed policy gate), `run_remediation.py` + `harvest_tasks.py` (agent remediation experiment), `analysis31.py`, `make_figures.py`.

Figures: scanner comparison, discovery surfaces, signature overhead, remediation outcomes — see `figures/`.

Headline findings: regex scanner precision 0.017 vs structure-aware 0.55 · 1,614 AI client constructions found · batch signing saves 51% of signature bytes · 1 silent agent failure in 64 runs, blocked by the policy gate.

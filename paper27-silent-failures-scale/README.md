# Paper 27 — Silent Failures at Scale: Does the Quiet-Failure Pattern Survive Real Tasks?

Code: `run_experiments.py` (SWE-bench Lite file-localisation arm), `run_humaneval.py` (HumanEval arm), `detectors.py` (three cheap trace-only detectors: schema, plausibility, mention), `analysis.py` (classification, taxa, detector scoring and figures from `results/numbers.json` in the paper build).

What it does: each execution presents a real GitHub issue (truncated issue text) and asks for exactly three fields — FILES, CONFIDENCE, APPROACH. Answers are classified under rules fixed before the runs as correct, loud, flagged, or silent. Context conditions (clean, stale, distractor, ambiguous) are applied to the presentation of real tasks only; tasks and ground truth — the file changed by the real merged pull request — are untouched.

Figures: outcome composition for the 0.5B and 1.5B models, silent share by condition, and detector performance — see `figures/`.

Headline findings: 872 executions in total (target 2,160; capped at 40% by shared-CPU compute, resumable runner) — SWE-bench Lite silent rate 49.0% at 0.5B (188/384) and 47.5% at 1.5B (76/160), loud failures 0 in the SWE arm at both sizes; HumanEval silent 224/328 (68.3%). Condition effects invert with model size: stale context is worst for the 0.5B (77/96 silent, 65 delivering the stale decoy) and safest-adjacent for the 1.5B, while ambiguity is safest for the 0.5B (88 flagged, 8 silent) and worst for the 1.5B (37/40 silent). Cheap trace-only detectors pooled catch only 35.2% of 264 SWE silent failures (24.5% at 0.5B vs 61.8% at 1.5B), with 0 false positives observed on only 9 correct executions. GAIA was gated and inaccessible; no GAIA numbers are claimed — HumanEval was substituted.

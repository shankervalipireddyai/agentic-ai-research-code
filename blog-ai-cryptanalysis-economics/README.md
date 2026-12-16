# AI Didn't Break Encryption. It Broke the Economics of Attack.

Evidence package for the article of the same name (LinkedIn / DZone, Dec 2026).

- `build_evidence.py` — generates all figures from `evidence.csv`. Every plotted number is
  taken verbatim from a cited public report. No experiments, no synthetic data, no invented results.
- `evidence.csv` — claim-by-claim source table: value, source, date, confidence.
  "AI-linked" attribution for breach incidents follows the reporting/filings cited.
- `figures/` — fig1 timeline, fig2 breach scale, fig3 breach growth, fig4 architecture (how it works).

Related code in this repo: `paper31-agent-pqc-migration` (autonomous crypto-discovery and
post-quantum migration for AI infrastructure), `paper29-pqc-migration-cost`,
`paper26-per-action-authorization`.

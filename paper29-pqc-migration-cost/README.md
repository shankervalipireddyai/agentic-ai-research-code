# Paper 29 — PQC Migration Cost at Deployed-Base Scale

Code: `fetch_ct.py` (Certificate Transparency sampling), `bench29.py` (primitive + handshake benchmarks), `analysis29.py` (corpus-weighted migration deltas).

Figures: CT corpus distribution, primitive costs, handshake profiles, migration deltas — see `figures/`.

Headline findings: 92.8% of 10,177 real certificates are RSA · 2.1% still SHA-1 · hybrid handshake +0.29 ms median CPU, +2,272 bytes · certificates grow +3,126 bytes on average under ML-DSA.

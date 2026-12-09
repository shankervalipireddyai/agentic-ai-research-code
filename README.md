# Agentic AI Research — Code & Figures

Public code, figures and experiment notes behind Shanker Valipireddy's research articles on agentic AI and post-quantum migration for AI infrastructure. Every number quoted in the articles comes from the code and measurements in this repo — real public datasets and traces, no synthetic data.

## Papers

### Paper 31 — Decrypt Now, Agent Now: Autonomous Crypto-Discovery and Post-Quantum Migration for AI Infrastructure
[`paper31-agent-pqc-migration/`](paper31-agent-pqc-migration/)

- Structure-aware crypto discovery across 24 real public agent/retrieval repositories (18,977 Python files, 5.04M lines): the classic regex scanner scored sample precision **0.017** (1 real finding in a hand-checked sample of 60, from 10,322 reports); the structure-aware scanner scored **0.55** and found **1,614 AI client transport constructions** (929 vector-store, 385 MCP, 304 agent-memory, 236 LLM API) that regex has no category for.
- 52 live endpoints probed: every certificate classical (39 ECDSA, 13 RSA), none post-quantum.
- Signed vector records: hybrid X25519+ML-KEM-768 handshake median unchanged (0.322 ms); an ML-DSA-65 signature is 3,309 bytes (+108% on a 768-dim vector record); batch signing cuts signature bytes **51%**.
- Small local agents attempting the migration themselves: 10 of 64 executions verifiable (15.6%), exactly **one silent failure** — on the post-quantum signing task. A fail-closed policy gate blocked it and none of the good migrations (gate: 1.12 µs median, 547,751 decisions/sec over 100,000 decisions).

LinkedIn article: [Your PQC Scanner Found 10,322 Problems. Only One Was Real.](https://www.linkedin.com/pulse/your-pqc-scanner-found-10322-problems-only-one-real-valipireddy-fvxqe/)

### Paper 29 — What Does Post-Quantum Migration Actually Cost? A Deployed-Base Measurement
[`paper29-pqc-migration-cost/`](paper29-pqc-migration-cost/)

- 10,177 real certificates sampled from a public Certificate Transparency log: **92.8% RSA** (90.2% RSA-2048), mean certificate 1,455 bytes, **215 certificates (2.1%) still SHA-1-signed**.
- 50,000 handshake sequences + 3,000 iterations per primitive: hybrid X25519+ML-KEM-768 adds **0.29 ms median** CPU but **+2,272 bytes** per handshake; full ML-DSA authentication **+7,437 bytes** per handshake (~7.4 GB per million).
- Corpus-weighted migration delta: certificates grow by a mean of **+3,126 bytes** (1,455 → 4,581 bytes, roughly tripling).
- Implementation caveat: ML-DSA signing measured 14.4 ms median in one portable binding vs 123 µs in an optimised build — name the implementation or the number means nothing.

LinkedIn article: [The Post-Quantum Bill Comes in Bytes, Not CPU Cycles](https://www.linkedin.com/pulse/post-quantum-bill-comes-bytes-cpu-cycles-shanker-valipireddy-ee7ae/)

## Author
Shanker Valipireddy — Architect / Associate Director, AI/ML & Agentic AI. [LinkedIn](https://www.linkedin.com/in/shankervalipireddy) · [Homepage](https://shankervalipireddyai.github.io/)

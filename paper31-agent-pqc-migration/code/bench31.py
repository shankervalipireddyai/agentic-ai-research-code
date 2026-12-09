"""Paper 31 — Experiment B: PQC cost on a signed vector-record workload,
plus the PQC policy-gate benchmark, plus a breakage model driven by
Paper 29's REAL CT certificate corpus (read from Paper 29's results files).

Implementations (same as Paper 29, for comparability):
  classical : cryptography 51.x (X25519, Ed25519, ECDSA-P256, RSA-2048-PSS)
  PQC       : pqcrypto 1.0.0 (ML-KEM-768, ML-DSA-44/65/87)
ML-DSA sign times in pqcrypto are portable-implementation times (~85-117x
slower than liboqs in Paper 13); every CPU claim is implementation-scoped.
Byte claims are FIPS 203/204 artefact sizes, re-verified in-run.

Outputs: results/transport_raw.csv, results/transport_summary.json,
results/breakage_model.csv, results/gate_raw.csv, results/gate_summary.json
"""
import csv, json, os, statistics, sys, time
from collections import Counter
import importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate31 import PQCGate, make_workload

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
P29 = os.path.expanduser("~/workspace/goals/agentic-ai-publication-program/files/Paper29_PQC_MigrationCost_Scale/results")

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.ec import SECP256R1, generate_private_key as ec_gen
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes
from pqcrypto.kem import ml_kem_768 as kem768
from pqcrypto.sign import ml_dsa_44 as dsa44, ml_dsa_65 as dsa65, ml_dsa_87 as dsa87

def med_us(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter_ns(); fn(); ts.append((time.perf_counter_ns() - t0) / 1e3)
    return statistics.median(ts), statistics.mean(ts)

rows = []
def rec(alg, op, n, msg_bytes, fn):
    m, mean = med_us(fn, n)
    rows.append(dict(algorithm=alg, operation=op, n=n, msg_bytes=msg_bytes,
                     median_us=round(m, 2), mean_us=round(mean, 2)))
    print(f"{alg} {op} msg={msg_bytes} n={n} median={m:.1f}us", flush=True)
    return m

# ---- artefact size verification (FIPS 203/204)
sizes = {}
pk, sk = kem768.keygen(); ct, ss = kem768.encaps(pk)
sizes["ML-KEM-768"] = dict(pk=len(pk), ct=len(ct), ss=len(ss))
assert (len(pk), len(ct)) == (1184, 1088), sizes["ML-KEM-768"]
for mod, nm in ((dsa44, "ML-DSA-44"), (dsa65, "ML-DSA-65"), (dsa87, "ML-DSA-87")):
    pk, sk = mod.keygen(); sig = mod.sign(sk, b"x" * 64)
    sizes[nm] = dict(pk=len(pk), sig=len(sig))
assert sizes["ML-DSA-65"]["sig"] == 3309 and sizes["ML-DSA-65"]["pk"] == 1952

# ---- signed vector-record workload
DIMS = [384, 768, 1536, 3072]
ed = Ed25519PrivateKey.generate()
ec = ec_gen(SECP256R1())
rsak = rsa.generate_private_key(public_exponent=65537, key_size=2048)
dsa_keys = {nm: mod.keygen() for nm, mod in
            (("ML-DSA-44", dsa44), ("ML-DSA-65", dsa65), ("ML-DSA-87", dsa87))}
summary = {"sizes": sizes, "dims": {}}
for dim in DIMS:
    msg = os.urandom(dim * 4)  # fp32 vector bytes; content irrelevant to sign cost, size is the variable
    d = {}
    rec("Ed25519", "sign", 1000, len(msg), lambda: ed.sign(msg))
    esig = ed.sign(msg)
    rec("Ed25519", "verify", 1000, len(msg), lambda: ed.public_key().verify(esig, msg))
    rec("ECDSA-P256", "sign", 1000, len(msg), lambda: ec.sign(msg, __import__("cryptography.hazmat.primitives.asymmetric.ec", fromlist=["ECDSA"]).ECDSA(hashes.SHA256())))
    rec("RSA-2048-PSS", "sign", 300, len(msg), lambda: rsak.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256()))
    for nm, mod in (("ML-DSA-44", dsa44), ("ML-DSA-65", dsa65), ("ML-DSA-87", dsa87)):
        pk, sk = dsa_keys[nm]
        rec(nm, "sign", 300, len(msg), lambda mod=mod, sk=sk: mod.sign(sk, msg))
        sg = mod.sign(sk, msg)
        rec(nm, "verify", 1000, len(msg), lambda mod=mod, pk=pk, sg=sg: mod.verify(pk, msg, sg))
        d[nm] = dict(sig_bytes=len(sg), overhead_pct=round(100.0 * len(sg) / len(msg), 2))
    d["Ed25519"] = dict(sig_bytes=64, overhead_pct=round(100.0 * 64 / len(msg), 2))
    summary["dims"][str(dim)] = d

# ---- hybrid key establishment (per connection)
rec("X25519", "keygen+derive", 3000, 0, lambda: X25519PrivateKey.generate().exchange(X25519PrivateKey.generate().public_key()))
def hybrid():
    pk, sk = kem768.keygen(); ct, ss = kem768.encaps(pk); kem768.decaps(sk, ct)
    X25519PrivateKey.generate().exchange(X25519PrivateKey.generate().public_key())
rec("HYBRID-X25519+MLKEM768", "full_establish", 3000, 0, hybrid)
_kpk, _ksk = kem768.keygen(); _kct, _kss = kem768.encaps(_kpk)
rec("ML-KEM-768", "keygen", 3000, 0, lambda: kem768.keygen())
rec("ML-KEM-768", "encaps", 3000, 0, lambda: kem768.encaps(_kpk))
rec("ML-KEM-768", "decaps", 3000, 0, lambda: kem768.decaps(_ksk, _kct))

# ---- handshake operation sequences (P29 profiles, same construction)
def seq(profile):
    x = X25519PrivateKey.generate(); x.exchange(X25519PrivateKey.generate().public_key())
    transcript = os.urandom(64)
    if profile == "hybrid" or profile == "hybrid_mldsa":
        pk2, sk2 = kem768.keygen(); ct2, _ = kem768.encaps(pk2); kem768.decaps(sk2, ct2)
    if profile == "hybrid_mldsa":
        pk3, sk3 = dsa_keys["ML-DSA-65"]; sg = dsa65.sign(sk3, transcript); dsa65.verify(pk3, transcript, sg)
    else:
        sg = ed.sign(transcript); ed.public_key().verify(sg, transcript)
for profile, n in (("classical_ed", 5000), ("hybrid_ed", 5000), ("hybrid_mldsa", 500)):
    m, mean = med_us(lambda: seq(profile), n)
    rows.append(dict(algorithm=profile, operation="handshake_sequence", n=n, msg_bytes=64,
                     median_us=round(m, 2), mean_us=round(mean, 2)))
    print(f"seq {profile} n={n} median={m:.1f}us", flush=True)
    summary[f"seq_{profile}"] = dict(n=n, median_ms=round(m / 1000, 4))

with open(os.path.join(RES, "transport_raw.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["algorithm", "operation", "n", "msg_bytes", "median_us", "mean_us"])
    w.writeheader(); w.writerows(rows)

# ---- breakage model on Paper 29's real per-cert migration table
mig = list(csv.DictReader(open(os.path.join(P29, "ct_migration_per_cert.csv"))))
TLS_RECORD = 16384; MSS_PAYLOAD = 1460; INIT_CWND = 10 * MSS_PAYLOAD
brows = []
for scheme in ("ML-DSA-44", "ML-DSA-65"):
    news = []
    for r in mig:
        if r.get("path") != scheme:
            continue
        try: news.append(int(r["new_der"]))
        except Exception: pass
    if not news: continue
    chain2 = sorted(2 * x for x in news)
    over_cwnd = sum(1 for c in chain2 if c + 2432 > INIT_CWND) / len(chain2)
    brows.append(dict(model="cert_chain_2cert", scheme=scheme, n=len(news),
                      median_new_cert_B=statistics.median(news),
                      median_chain2_B=statistics.median(chain2),
                      pct_chains_over_init_cwnd=round(100 * over_cwnd, 2),
                      extra_packets_median=statistics.median([max(0, (c + 2432) // MSS_PAYLOAD - (c // 2) // MSS_PAYLOAD) for c in chain2[:2000]])))
# vector batch model: per-record signing vs per-batch signing at TLS record limit
for dim in DIMS:
    vec = dim * 4
    for batch in (1, 10, 100, 1000):
        per_record = batch * (vec + 3309 + 64)
        per_batch = batch * (vec + 64) + 3309
        brows.append(dict(model="vector_batch", scheme=f"dim{dim}_batch{batch}", n=batch,
                          median_new_cert_B="", median_chain2_B="",
                          pct_chains_over_init_cwnd="",
                          extra_packets_median="",
                          per_record_bytes=per_record, per_batch_bytes=per_batch,
                          tls_records_per_record=max(1, -(-per_record // batch // TLS_RECORD)),
                          saving_pct=round(100 * (1 - per_batch / per_record), 2)))
with open(os.path.join(RES, "breakage_model.csv"), "w", newline="") as fh:
    fields = sorted({k for r in brows for k in r})
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(brows)
summary["breakage"] = brows

# ---- gate benchmark (workload derived from Experiment A findings if present)
actions = make_workload(os.path.join(RES, "findings_agent.csv"))
gate = PQCGate()
lat = []
decisions = Counter()
N_GATE = 100000
t_all = time.perf_counter()
for i in range(N_GATE):
    a = actions[i % len(actions)]
    t0 = time.perf_counter_ns(); d = gate.decide(a); lat.append((time.perf_counter_ns() - t0) / 1e3)
    decisions[d] += 1
wall = time.perf_counter() - t_all
lat.sort()
gsum = dict(workload_actions=len(actions), n_decisions=N_GATE,
            median_us=round(lat[len(lat) // 2], 2),
            p95_us=round(lat[int(len(lat) * 0.95)], 2),
            decisions_per_s=round(N_GATE / wall, 1), outcomes=dict(decisions))
with open(os.path.join(RES, "gate_summary.json"), "w") as fh: json.dump(gsum, fh, indent=2)
summary["gate"] = gsum
print("gate:", gsum, flush=True)

with open(os.path.join(RES, "transport_summary.json"), "w") as fh: json.dump(summary, fh, indent=2)
print("transport done")

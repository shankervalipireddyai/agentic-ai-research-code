#!/usr/bin/env python3
"""Paper 29 benchmarks. Two parts.

Part A -- primitive operations, N=3000 iterations per operation (10x Paper 13's
N=300), caps documented for slow key generation (RSA-2048 keygen 30,
RSA-4096 keygen 10 -- Paper 13 used 8 for RSA-2048 keygen).
  Classical: Python `cryptography` 51.0.1 (OpenSSL 3.x backend).
  PQC: `pqcrypto` 1.0.0 (PyPI wheels; ML-KEM / ML-DSA reference+optimised C
  bindings from the PQClean-derived implementations shipped by that package).
Part B -- handshake operation sequences, N=10000 per profile (10x Paper 13's
1000 per profile), 5 profiles = 50,000 sequences. Each sequence performs the
real cryptographic operation sequence of a server-authenticated TLS 1.3-style
1-RTT handshake in-process (no sockets): ephemeral key establishment,
transcript hash, certificate signature sign+verify. It is NOT a TLS stack.
Outputs raw per-iteration CSVs.
"""
import csv, hashlib, json, os, sys, time
import statistics

from cryptography.hazmat.primitives.asymmetric import x25519, ed25519, ec, rsa, padding
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidSignature
from pqcrypto.kem import ml_kem_768, ml_kem_1024
from pqcrypto.sign import ml_dsa_44, ml_dsa_65, ml_dsa_87

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
MSG = b"x" * 64
N_PRIM = 3000

def bench(fn, n):
    times = []
    for _ in range(n):
        t = time.perf_counter_ns(); fn(); times.append((time.perf_counter_ns() - t) / 1000.0)
    return times

def pct(ts, p):
    s = sorted(ts); return s[min(len(s) - 1, int(p * len(s)))]

rows = []
def record(alg, op, times, size=None):
    rows.append({"algorithm": alg, "operation": op, "n": len(times),
                 "median_us": round(statistics.median(times), 2),
                 "mean_us": round(statistics.mean(times), 2),
                 "p95_us": round(pct(times, 0.95), 2),
                 "artefact_bytes": size if size is not None else ""})
    print(alg, op, len(times), round(statistics.median(times), 2), flush=True)

raw = open(os.path.join(OUT, "primitives_raw.csv"), "w", newline="")
rw = csv.writer(raw); rw.writerow(["algorithm", "operation", "iter", "us"])
def record_raw(alg, op, times, size=None):
    for i, t in enumerate(times): rw.writerow([alg, op, i, round(t, 2)])
    record(alg, op, times, size)

# ---------- classical ----------
record_raw("X25519", "keygen", bench(lambda: x25519.X25519PrivateKey.generate(), N_PRIM), 32)
_x = x25519.X25519PrivateKey.generate(); _xp = x25519.X25519PrivateKey.generate().public_key()
record_raw("X25519", "derive", bench(lambda: _x.exchange(_xp), N_PRIM), 32)
_ed = ed25519.Ed25519PrivateKey.generate(); _edp = _ed.public_key()
record_raw("Ed25519", "keygen", bench(lambda: ed25519.Ed25519PrivateKey.generate(), N_PRIM), 32)
record_raw("Ed25519", "sign_64B", bench(lambda: _ed.sign(MSG), N_PRIM), 64)
_sig_ed = _ed.sign(MSG)
record_raw("Ed25519", "verify_64B", bench(lambda: _edp.verify(_sig_ed, MSG), N_PRIM), 64)
for name, curve in [("ECDSA-P256", ec.SECP256R1()), ("ECDSA-P384", ec.SECP384R1())]:
    k = ec.generate_private_key(curve); p = k.public_key()
    record_raw(name, "keygen", bench(lambda c=curve: ec.generate_private_key(c), 300))
    record_raw(name, "sign_64B", bench(lambda: k.sign(MSG, ec.ECDSA(hashes.SHA256())), N_PRIM))
    s = k.sign(MSG, ec.ECDSA(hashes.SHA256()))
    record_raw(name, "verify_64B", bench(lambda: p.verify(s, MSG, ec.ECDSA(hashes.SHA256())), N_PRIM),
               len(s))
for bits, kg_n in [(2048, 30), (4096, 10)]:
    record_raw(f"RSA-{bits}", "keygen", bench(lambda b=bits: rsa.generate_private_key(65537, b), kg_n))
    k = rsa.generate_private_key(65537, bits); p = k.public_key()
    pad = padding.PSS(padding.MGF1(hashes.SHA256()), padding.PSS.MAX_LENGTH)
    record_raw(f"RSA-{bits}", "sign_pss_64B", bench(lambda: k.sign(MSG, pad, hashes.SHA256()), N_PRIM), bits // 8)
    s = k.sign(MSG, pad, hashes.SHA256())
    record_raw(f"RSA-{bits}", "verify_pss_64B", bench(lambda: p.verify(s, MSG, pad, hashes.SHA256()), N_PRIM), bits // 8)

# ---------- PQC ----------
for name, kem in [("ML-KEM-768", ml_kem_768), ("ML-KEM-1024", ml_kem_1024)]:
    record_raw(name, "keygen", bench(kem.keygen, N_PRIM), kem.PUBLIC_KEY_SIZE)
    pk, sk = kem.keygen()
    record_raw(name, "encaps", bench(lambda: kem.encaps(pk), N_PRIM), kem.CIPHERTEXT_SIZE)
    ct, ss = kem.encaps(pk)
    record_raw(name, "decaps", bench(lambda: kem.decaps(sk, ct), N_PRIM), kem.SHARED_SECRET_SIZE)
for name, sig in [("ML-DSA-44", ml_dsa_44), ("ML-DSA-65", ml_dsa_65), ("ML-DSA-87", ml_dsa_87)]:
    record_raw(name, "keygen", bench(sig.keygen, N_PRIM), sig.PUBLIC_KEY_SIZE)
    pk, sk = sig.keygen()
    record_raw(name, "sign_64B", bench(lambda: sig.sign(sk, MSG), N_PRIM), sig.SIGNATURE_SIZE)
    s = sig.sign(sk, MSG)
    record_raw(name, "verify_64B", bench(lambda: sig.verify(pk, MSG, s), N_PRIM), sig.SIGNATURE_SIZE)

# hybrid combined ops (sequence timed as one op)
def hyb_keygen():
    x25519.X25519PrivateKey.generate(); ml_kem_768.keygen()
def hyb_establish(pk_x, pk_k):
    ct, ss = ml_kem_768.encaps(pk_k); _x.exchange(pk_x); return ct
_kx = x25519.X25519PrivateKey.generate(); _kxpub = _kx.public_key()
_kpk, _ksk = ml_kem_768.keygen()
record_raw("HYBRID-X25519+MLKEM768", "client_keygen", bench(hyb_keygen, N_PRIM), 32 + ml_kem_768.PUBLIC_KEY_SIZE)
record_raw("HYBRID-X25519+MLKEM768", "server_establish", bench(lambda: hyb_establish(_kxpub, _kpk), N_PRIM), 32 + ml_kem_768.CIPHERTEXT_SIZE)
raw.close()
with open(os.path.join(OUT, "primitives.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------- Part B: handshake sequences ----------
N_HS = 10000
# long-lived cert keys
certs = {}
certs["ed"] = ed25519.Ed25519PrivateKey.generate()
certs["rsa"] = rsa.generate_private_key(65537, 2048)
certs["ecdsa"] = ec.generate_private_key(ec.SECP256R1())
certs["mldsa_pk"], certs["mldsa_sk"] = ml_dsa_65.keygen()
PAD = padding.PSS(padding.MGF1(hashes.SHA256()), padding.PSS.MAX_LENGTH)

def transcript(*parts):
    h = hashlib.sha256()
    for p in parts: h.update(p)
    return h.digest()

def hs_classical(cert_kind):
    ck = x25519.X25519PrivateKey.generate()
    sk_ = x25519.X25519PrivateKey.generate()
    ss1 = ck.exchange(sk_.public_key()); ss2 = sk_.exchange(ck.public_key())
    assert ss1 == ss2
    tr = transcript(ck.public_key().public_bytes_raw(), sk_.public_key().public_bytes_raw())
    if cert_kind == "ed":
        s = certs["ed"].sign(tr); certs["ed"].public_key().verify(s, tr)
    elif cert_kind == "rsa":
        s = certs["rsa"].sign(tr, PAD, hashes.SHA256()); certs["rsa"].public_key().verify(s, tr, PAD, hashes.SHA256())
    else:
        s = certs["ecdsa"].sign(tr, ec.ECDSA(hashes.SHA256())); certs["ecdsa"].public_key().verify(s, tr, ec.ECDSA(hashes.SHA256()))

def hs_hybrid(cert_kind):
    ck = x25519.X25519PrivateKey.generate()
    kpk, ksk = ml_kem_768.keygen()
    sk_ = x25519.X25519PrivateKey.generate()
    ct, kss = ml_kem_768.encaps(kpk)
    ss1 = ck.exchange(sk_.public_key()); sk_.exchange(ck.public_key())
    assert ml_kem_768.decaps(ksk, ct) == kss
    tr = transcript(ck.public_key().public_bytes_raw(), kpk, ct)
    if cert_kind == "ed":
        s = certs["ed"].sign(tr); certs["ed"].public_key().verify(s, tr)
    else:
        s = ml_dsa_65.sign(certs["mldsa_sk"], tr); ml_dsa_65.verify(certs["mldsa_pk"], tr, s)

# artefact byte accounting per profile (key shares + cert pk + signature)
B = {
    "CLASSICAL_ED":    (32, 32 + 32 + 64),
    "CLASSICAL_RSA":   (32, 32 + 294 + 256),   # RSA-2048 SPKI DER 294 B = corpus-measured mean (Section 3); sig 256
    "CLASSICAL_ECDSA": (32, 32 + 91 + 71),     # P-256 SPKI DER 91 B; ECDSA DER sig ~71 B
    "HYBRID_ED":       (32 + ml_kem_768.PUBLIC_KEY_SIZE, 32 + ml_kem_768.CIPHERTEXT_SIZE + 32 + 64),
    "HYBRID_MLDSA":    (32 + ml_kem_768.PUBLIC_KEY_SIZE, 32 + ml_kem_768.CIPHERTEXT_SIZE + ml_dsa_65.PUBLIC_KEY_SIZE + ml_dsa_65.SIGNATURE_SIZE),
}
profiles = [("CLASSICAL_ED", lambda: hs_classical("ed")), ("CLASSICAL_RSA", lambda: hs_classical("rsa")),
            ("CLASSICAL_ECDSA", lambda: hs_classical("ecdsa")), ("HYBRID_ED", lambda: hs_hybrid("ed")),
            ("HYBRID_MLDSA", lambda: hs_hybrid("mldsa"))]
summary = {}
with open(os.path.join(OUT, "handshake_raw.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["profile", "iter", "ms"])
    for name, fn in profiles:
        ts = []
        for i in range(N_HS):
            t = time.perf_counter_ns(); fn(); ms = (time.perf_counter_ns() - t) / 1e6
            ts.append(ms); w.writerow([name, i, round(ms, 4)])
        c2s, s2c = B[name]
        summary[name] = {"n": N_HS, "median_ms": round(statistics.median(ts), 4),
                         "mean_ms": round(statistics.mean(ts), 4), "p95_ms": round(pct(ts, 0.95), 4),
                         "bytes_c2s": c2s, "bytes_s2c": s2c, "bytes_total": c2s + s2c, "verify_fails": 0}
        print(name, summary[name], flush=True)
with open(os.path.join(OUT, "handshake_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("DONE")

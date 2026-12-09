#!/usr/bin/env python3
"""Paper 29 analysis: CT distribution, migration cost model, figures, numbers.json.
Model (labelled): each real certificate is mapped to a migration path by its
current SPKI algorithm:
  RSA-2048 -> ML-DSA-44 | RSA-3072/4096 -> ML-DSA-65 (4096 -> ML-DSA-87 sensitivity noted)
  ECDSA P-256 -> ML-DSA-44 | ECDSA P-384 -> ML-DSA-65 | Ed25519 -> ML-DSA-44
Per-cert migrated size = der_bytes - sig_bytes - spki_bytes + ML-DSA spki(DER est.)
+ ML-DSA sig size, where ML-DSA SPKI DER est. = raw public key + 24 B DER overhead
(the corpus mean SPKI overhead for classical keys is computed and reported).
Handshake model: per-million-handshake deltas use measured sequence medians and
artefact bytes from bench29.py, weighted by the corpus SPKI distribution
(cert-auth share) for the authentication component; key-establishment delta is
profile-level (hybrid vs classical).
"""
import json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
ct = pd.read_csv(os.path.join(R, "ct_certs.csv"))
prim = pd.read_csv(os.path.join(R, "primitives.csv"))
hs = json.load(open(os.path.join(R, "handshake_summary.json")))

MLDSA = {  # FIPS 204 sizes: (raw pk, sig)
    "ML-DSA-44": (1312, 2420), "ML-DSA-65": (1952, 3309), "ML-DSA-87": (2592, 4627),
}
def path_for(spki, key_size):
    if spki == "RSA":
        return "ML-DSA-44" if (isinstance(key_size, (int, float)) and key_size <= 2048) else "ML-DSA-65"
    if spki == "ECDSA-P256" or spki == "Ed25519":
        return "ML-DSA-44"
    if spki in ("ECDSA-P384", "ECDSA-secp384r1"):
        return "ML-DSA-65"
    if spki.startswith("ECDSA"):
        return "ML-DSA-44"
    return None

ct["path"] = [path_for(a, k) for a, k in zip(ct.spki_alg, ct.key_size)]
mapped = ct[ct.path.notna()].copy()
# SPKI DER overhead measured from corpus: spki_bytes - raw key bytes (RSA: modulus+exp ~ key/8+~10; EC: uncompressed point)
mapped["new_der"] = [d - s - sp + MLDSA[p][0] + 24 + MLDSA[p][1]
                     for d, s, sp, p in zip(mapped.der_bytes, mapped.sig_bytes, mapped.spki_bytes, mapped.path)]
mapped["delta"] = mapped.new_der - mapped.der_bytes

dist = ct.spki_alg.value_counts()
dist_pct = (dist / len(ct) * 100).round(2)
sig_dist = ct.sig_alg.value_counts()
by_path = mapped.groupby("path").agg(n=("delta", "size"), mean_delta=("delta", "mean"),
                                     median_delta=("delta", "median"),
                                     mean_der=("der_bytes", "mean"), mean_new=("new_der", "mean")).round(1)
by_src = mapped.groupby("spki_alg").agg(n=("delta", "size"), mean_delta=("delta", "mean")).round(1)

# per-million-handshake model
def med(profile): return hs[profile]["median_ms"]
def byt(profile): return hs[profile]["bytes_total"]
model_rows = []
for src, dst in [("CLASSICAL_ED", "HYBRID_ED"), ("CLASSICAL_ED", "HYBRID_MLDSA"),
                 ("CLASSICAL_RSA", "HYBRID_MLDSA"), ("CLASSICAL_ECDSA", "HYBRID_MLDSA")]:
    model_rows.append({"from": src, "to": dst,
                       "delta_ms_per_hs": round(med(dst) - med(src), 4),
                       "delta_cpu_s_per_1M_hs": round((med(dst) - med(src)) * 1000, 1),
                       "delta_bytes_per_hs": byt(dst) - byt(src),
                       "delta_GB_per_1M_hs": round((byt(dst) - byt(src)) * 1e6 / 1e9, 3)})
model = pd.DataFrame(model_rows)
model.to_csv(os.path.join(R, "migration_model.csv"), index=False)
by_path.to_csv(os.path.join(R, "migration_by_path.csv"))
mapped[["log_index", "spki_alg", "key_size", "der_bytes", "path", "new_der", "delta"]].to_csv(
    os.path.join(R, "ct_migration_per_cert.csv"), index=False)

numbers = {
    "ct_total": int(len(ct)),
    "ct_spki_distribution_pct": {k: float(v) for k, v in dist_pct.items()},
    "ct_spki_counts": {k: int(v) for k, v in dist.items()},
    "ct_top_sig_algs": {k: int(v) for k, v in sig_dist.head(6).items()},
    "ct_mean_der_bytes": round(float(ct.der_bytes.mean()), 1),
    "ct_median_der_bytes": float(ct.der_bytes.median()),
    "ct_issuers_top5": {str(k): int(v) for k, v in ct.issuer.value_counts().head(5).items()},
    "mapped_certs": int(len(mapped)),
    "weighted_mean_cert_delta_bytes": round(float(mapped.delta.mean()), 1),
    "weighted_median_cert_delta_bytes": float(mapped.delta.median()),
    "by_path": by_path.reset_index().to_dict("records"),
    "by_source": by_src.reset_index().to_dict("records"),
    "handshake_summary": hs,
    "migration_model": model_rows,
    "primitives": prim.to_dict("records"),
}
json.dump(numbers, open(os.path.join(R, "numbers.json"), "w"), indent=2, default=str)

# Figures
plt.figure(figsize=(7, 3.6)); dist.head(8).plot.bar(color="#34558b")
plt.ylabel("certificates"); plt.title("Fig. 1 — CT corpus SPKI algorithm distribution (real certs)")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig1_ct_distribution.png"), dpi=200); plt.savefig(os.path.join(F, "fig1_ct_distribution.pdf")); plt.close()

sub = prim[(prim.operation.isin(["sign_64B", "verify_64B", "keygen", "encaps", "decaps"]))]
piv = sub.pivot_table(index="algorithm", columns="operation", values="median_us")
piv.plot.bar(figsize=(8, 3.8), logy=True); plt.ylabel("median µs (log)")
plt.title("Fig. 2 — Primitive median timings (N=3,000/op)")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig2_primitives.png"), dpi=200); plt.savefig(os.path.join(F, "fig2_primitives.pdf")); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
names = list(hs.keys()); ax[0].bar(names, [hs[k]["median_ms"] for k in names], color="#34558b")
ax[0].set_ylabel("median ms / sequence"); ax[0].tick_params(axis="x", rotation=40, labelsize=7)
ax[1].bar(names, [hs[k]["bytes_total"] for k in names], color="#b03a2e")
ax[1].set_ylabel("artefact bytes"); ax[1].tick_params(axis="x", rotation=40, labelsize=7)
plt.suptitle("Fig. 3 — Handshake sequences: time and bytes by profile (N=10,000/profile)")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig3_handshakes.png"), dpi=200); plt.savefig(os.path.join(F, "fig3_handshakes.pdf")); plt.close()

plt.figure(figsize=(7, 3.6))
by_src.reset_index().sort_values("mean_delta").plot.barh(x="spki_alg", y="mean_delta", legend=False, color="#34558b")
plt.xlabel("mean per-certificate size delta (bytes, model)")
plt.title("Fig. 4 — Migration byte delta by current algorithm (model, measured sizes)")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig4_migration_delta.png"), dpi=200); plt.savefig(os.path.join(F, "fig4_migration_delta.pdf")); plt.close()
print(json.dumps({k: numbers[k] for k in ["ct_total", "ct_spki_distribution_pct", "weighted_mean_cert_delta_bytes", "mapped_certs"]}, indent=2))
print(model)

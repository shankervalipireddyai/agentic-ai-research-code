#!/usr/bin/env python3
"""Fetch real certificates from Cloudflare Nimbus2026 CT log (RFC 6962 get-entries).
Keeps only entry_type 0 (x509_entry) -- actual certificates, not precertificates.
Writes incrementally per batch so partial progress is never lost.
Two documented ranges are sampled (see data/provenance in BUILD_NOTES):
  A: log indices [0, 60000)          -- the log's opening segment
  B: log indices [tree_size-40000, tree_size) -- the log's live tail at retrieval
     (tree_size = 6,869,268,052 from get-sth on 2026-12-06)
Source: https://ct.cloudflare.com/logs/nimbus2026/ct/v1/get-entries
Retrieved 2026-12-06. CT entries are public by design (RFC 6962/9162); the log is
operated by Cloudflare. No licence restricts research use of public log entries.
NOTE: an earlier sequential run of this script reached 8,522 certs from 57,344
entries before being superseded by this two-range version (log in
results/ct_fetch_run1.log); its rows were held in memory and not persisted --
recorded here for honesty, not used.
"""
import base64, csv, json, struct, sys, time, urllib.request
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import rsa, ec, ed25519, ed448, dsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

BASE = "https://ct.cloudflare.com/logs/nimbus2026/ct/v1/get-entries"
OUT = sys.argv[1] if len(sys.argv) > 1 else "../results/ct_certs.csv"
TARGET = 11000
RANGES = [(0, 60000), (6869268052 - 40000, 6869268052)]

def parse_leaf(leaf_b64):
    raw = base64.b64decode(leaf_b64)
    if struct.unpack(">H", raw[10:12])[0] != 0:
        return None
    ln = int.from_bytes(raw[12:15], "big")
    return raw[15:15 + ln]

def row_for(idx, der):
    cert = x509.load_der_x509_certificate(der)
    pk = cert.public_key()
    if isinstance(pk, rsa.RSAPublicKey): spki, ksize = "RSA", pk.key_size
    elif isinstance(pk, ec.EllipticCurvePublicKey): spki, ksize = f"ECDSA-{pk.curve.name}", pk.curve.key_size
    elif isinstance(pk, ed25519.Ed25519PublicKey): spki, ksize = "Ed25519", 256
    elif isinstance(pk, ed448.Ed448PublicKey): spki, ksize = "Ed448", 448
    elif isinstance(pk, dsa.DSAPublicKey): spki, ksize = "DSA", pk.key_size
    else: spki, ksize = type(pk).__name__, ""
    cn = cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)
    return {"log_index": idx, "sig_alg": cert.signature_algorithm_oid._name,
            "sig_alg_oid": cert.signature_algorithm_oid.dotted_string,
            "spki_alg": spki, "key_size": ksize,
            "issuer": cert.issuer.rfc4514_string()[:200],
            "subject_cn": (cn[0].value if cn else "")[:120],
            "not_before": cert.not_valid_before_utc.isoformat(),
            "not_after": cert.not_valid_after_utc.isoformat(),
            "serial": format(cert.serial_number, "x"), "der_bytes": len(der),
            "sig_bytes": len(cert.signature),
            "spki_bytes": len(pk.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo))}

fields = None; kept = 0; fetched = 0
fout = open(OUT, "w", newline=""); writer = None
for lo, hi in RANGES:
    start = lo
    while start < hi and kept < TARGET:
        url = f"{BASE}?start={start}&end={min(start + 999, hi - 1)}"
        data = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r: data = json.load(r)
                break
            except Exception as e:
                print("retry", start, e, flush=True); time.sleep(5)
        if data is None: print("FAILED", start, flush=True); break
        entries = data.get("entries", [])
        if not entries: break
        fetched += len(entries)
        for ei, e in enumerate(entries):
            der = parse_leaf(e["leaf_input"])
            if der is None: continue
            try: row = row_for(start + ei, der)
            except Exception: continue
            if writer is None:
                writer = csv.DictWriter(fout, fieldnames=list(row.keys())); writer.writeheader()
            writer.writerow(row); kept += 1
        fout.flush(); start += len(entries)
        print(f"range@{lo} fetched={fetched} kept={kept} next={start}", flush=True)
    if kept >= TARGET: break
fout.close()
meta = {"log": "Cloudflare Nimbus2026", "url": BASE, "retrieved": "2026-12-06",
        "ranges": RANGES, "entries_fetched": fetched, "x509_certs_kept": kept,
        "tree_size_at_retrieval": 6869268052}
json.dump(meta, open(OUT.replace(".csv", "_meta.json"), "w"), indent=2)
print(json.dumps(meta))

"""Paper 31 — Experiment A (runtime stage): probe the live TLS endpoints
that the discovery corpus would actually contact.

Reads results/endpoints.csv (hostnames extracted from real repo code and
config by discovery.py), filters to plausible service endpoints, connects
with SNI, and records what is actually served today: negotiated TLS
version and cipher, certificate signature algorithm, subject-public-key
algorithm and size, issuer. This is the runtime half of the AI-CBOM: what
the code says vs what the wire does.

Output: results/tls_probes.csv
"""
import csv, os, socket, ssl, sys
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import rsa, ec, ed25519, dsa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

SKIP_SUBSTR = ("localhost", "example.", "schemas.", "w3.org", "github.com",
               "githubusercontent", "pypi.org", "npmjs", "docker.", "readthedocs",
               "google.com/maps", "schema.org", "xml", "localhost")
SKIP_EXACT = {"127.0.0.1", "0.0.0.0"}

def main(limit=80):
    hosts = []
    seen = set()
    for r in csv.DictReader(open(os.path.join(RES, "endpoints.csv"))):
        h = r["host"].strip().lower()
        if h in seen or h in SKIP_EXACT or any(s in h for s in SKIP_SUBSTR):
            continue
        if "." not in h or h.replace(".", "").isdigit():
            continue
        seen.add(h); hosts.append(h)
    hosts = hosts[:limit]
    rows = []
    ctx = ssl.create_default_context()
    # This VM reaches the internet through an HTTP egress proxy; tunnel via
    # CONNECT when a proxy is configured, else connect directly. Proxy
    # credentials come from the environment and are never logged.
    import base64, http.client
    from urllib.parse import urlparse
    proxy = None
    purl = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    if purl:
        u = urlparse(purl)
        proxy = (u.hostname, u.port or 3128,
                 base64.b64encode(f"{u.username}:{u.password}".encode()).decode() if u.username else None)
    def connect_tls(h):
        if proxy:
            ph, pp, auth = proxy
            conn = http.client.HTTPConnection(ph, pp, timeout=10)
            headers = {"Proxy-Authorization": f"Basic {auth}"} if auth else {}
            conn.set_tunnel(h, 443, headers=headers)
            conn.connect()
            raw = conn.sock
        else:
            raw = socket.create_connection((h, 443), timeout=8)
        return ctx.wrap_socket(raw, server_hostname=h)
    for h in hosts:
        row = dict(host=h, ok="", tls_version="", cipher="", sig_alg="",
                   spki_alg="", key_size="", issuer="", error="")
        try:
            with connect_tls(h) as s:
                    row["ok"] = 1
                    row["tls_version"] = s.version() or ""
                    row["cipher"] = (s.cipher() or ("",))[0]
                    der = s.getpeercert(binary_form=True)  # noqa
            cert = x509.load_der_x509_certificate(der)
            row["sig_alg"] = cert.signature_algorithm_oid._name
            pk = cert.public_key()
            if isinstance(pk, rsa.RSAPublicKey):
                row["spki_alg"], row["key_size"] = "RSA", pk.key_size
            elif isinstance(pk, ec.EllipticCurvePublicKey):
                row["spki_alg"], row["key_size"] = "ECDSA", pk.curve.name
            elif isinstance(pk, ed25519.Ed25519PublicKey):
                row["spki_alg"], row["key_size"] = "Ed25519", 256
            elif isinstance(pk, dsa.DSAPublicKey):
                row["spki_alg"], row["key_size"] = "DSA", pk.key_size
            else:
                row["spki_alg"] = type(pk).__name__
            row["issuer"] = cert.issuer.rfc4514_string()[:120]
        except Exception as e:
            row["ok"] = 0
            row["error"] = f"{type(e).__name__}: {e}"[:160]
        rows.append(row)
        print(h, row["ok"], row["tls_version"], row["spki_alg"], row["sig_alg"], flush=True)
    with open(os.path.join(RES, "tls_probes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r["ok"] == 1]
    print(f"probed={len(rows)} ok={len(ok)}")

if __name__ == "__main__":
    main()

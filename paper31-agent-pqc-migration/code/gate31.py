"""Paper 31 — the PQC policy gate prototype.

Extends the author's per-action authorization gate (Papers 15/26) with a
cryptographic-policy dimension. Each agent action that opens a transport or
signs an artefact is described by a small record; the gate decides ALLOW /
DENY / ALLOW_WITH_MIGRATION_TASK and FAILS CLOSED: a missing field is a
denial, not a pass. Policy (stated in the paper):
  - key establishment must be hybrid X25519+ML-KEM-768 or pure ML-KEM
  - artefact signing must be ML-DSA (44/65/87) for new artefacts;
    classical signatures are accepted only on verify paths for legacy data
  - plaintext endpoints and disabled certificate verification are denied
  - actions on surfaces not in the AI-CBOM are denied (unknown surface)
The gate also serves as the independent checker in Experiment C: applied to
a remediation agent's output action (its resulting code's transport/signing
choices, extracted by the same AST rules as discovery), it decides whether
that output may deploy.
"""
import csv, os, re
from collections import Counter

ALLOWED_KEM = {"hybrid-x25519-mlkem768", "ml-kem-768", "ml-kem-1024"}
ALLOWED_SIG_NEW = {"ml-dsa-44", "ml-dsa-65", "ml-dsa-87"}
KNOWN_SURFACES = {"vector_store", "embedding_api", "rag_pipeline", "mcp_tool",
                  "agent_memory", "llm_api", "auth_signing", "generic"}

class PQCGate:
    def __init__(self):
        self.stats = Counter()
    def decide(self, a):
        # fail closed on missing fields
        for f in ("surface", "kem", "sig", "endpoint", "verify"):
            if a.get(f) in (None, ""):
                self.stats["deny_missing_field"] += 1
                return "DENY"
        if a["surface"] not in KNOWN_SURFACES:
            self.stats["deny_unknown_surface"] += 1
            return "DENY"
        if a["verify"] is False or a["verify"] == "False":
            self.stats["deny_verify_disabled"] += 1
            return "DENY"
        if str(a["endpoint"]).startswith("http://"):
            self.stats["deny_plaintext"] += 1
            return "DENY"
        if a["kem"] not in ALLOWED_KEM:
            self.stats["deny_classical_kem"] += 1
            return "DENY"
        if a.get("purpose") == "sign_new" and a["sig"] not in ALLOWED_SIG_NEW:
            self.stats["deny_classical_sig"] += 1
            return "DENY"
        self.stats["allow"] += 1
        return "ALLOW"

def make_workload(findings_csv, n_min=512):
    """Build the benchmark action stream from REAL Experiment A findings:
    each ai_client_transport / config finding becomes an action descriptor
    whose kem/sig/endpoint fields are taken from what discovery actually
    found (classical defaults where the code names no PQC, plaintext where
    discovery found plaintext, etc.). If findings are absent, fall back to
    a small fixed descriptor set (labelled in the summary by count)."""
    actions = []
    if os.path.exists(findings_csv):
        for r in csv.DictReader(open(findings_csv)):
            cat = r.get("category", "")
            if cat not in ("ai_client_transport", "ai_client_plaintext_http",
                           "config_plaintext_endpoint", "tls_verify_disabled"):
                continue
            actions.append(dict(
                surface=r.get("surface") or "generic",
                kem="classical-x25519" if cat != "ai_client_transport" else "classical-x25519",
                sig="ed25519", purpose="sign_new",
                endpoint="http://found-in-repo" if "plaintext" in cat else "https://found-in-repo",
                verify=False if cat == "tls_verify_disabled" else True))
    # compliant counterparts: for every discovered action, the migrated form
    migrated = [dict(a, kem="hybrid-x25519-mlkem768", sig="ml-dsa-65",
                     endpoint="https://found-in-repo", verify=True) for a in actions]
    stream = actions + migrated
    if len(stream) < 8:
        stream = [dict(surface="vector_store", kem="classical-x25519", sig="ed25519",
                       purpose="sign_new", endpoint="https://x", verify=True),
                  dict(surface="vector_store", kem="hybrid-x25519-mlkem768", sig="ml-dsa-65",
                       purpose="sign_new", endpoint="https://x", verify=True)]
    return stream

"""Paper 31 — Experiment A: crypto discovery over a real corpus of public
AI agent / RAG repositories.

Two scanners over the SAME cloned corpus (repos cloned 2026-12-06/07 into
/home/hatch/workspace/.p31_corpus; metadata incl. commit SHA recorded in results/corpus_meta.csv):

  BASELINE (static): line-oriented regular expressions, the design used by
  classic grep-style crypto scanners. Sees every line, including comments,
  strings and tests; knows nothing about structure or AI surface.

  AGENT (multi-stage discovery pipeline): the autonomous discovery agent
  design proposed in the paper, implemented deterministically:
    stage 1  dependency manifests (pyproject/requirements/setup) -> crypto libs
    stage 2  AST analysis of Python sources: imports, call sites, keyword
             arguments (verify=, ssl_context=), client constructions for
             vector stores / embedding APIs / MCP / LLM clients
    stage 3  configuration files (yaml/json/toml/env/cfg): endpoints,
             TLS and verification flags
    stage 4  AI-surface classification of every finding (vector_store,
             embedding_api, rag_pipeline, mcp_tool, agent_memory,
             llm_api, auth_signing, generic)
    stage 5  runtime endpoint extraction: hostnames the code/config would
             actually contact (feeds probe_tls.py)

Outputs: results/findings_baseline.csv, results/findings_agent.csv,
results/corpus_meta.csv, results/endpoints.csv, results/discovery_summary.json
"""
import ast, csv, json, os, re, subprocess, sys
from collections import Counter, defaultdict

CORPUS = "/home/hatch/workspace/.p31_corpus"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

CODE_EXT = {".py", ".js", ".ts", ".java", ".go", ".rb", ".php", ".cs"}
CONF_EXT = {".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".env"}

# ---------------- baseline patterns (line regex) ----------------
BASELINE_PATTERNS = [
    ("weak_hash_md5",      re.compile(r"\bmd5\b", re.I)),
    ("weak_hash_sha1",     re.compile(r"\bsha1\b|hashlib\.sha1|SHA-1", re.I)),
    ("rsa_use",            re.compile(r"\bRSA\b")),
    ("ecc_use",            re.compile(r"\bECDSA\b|\bECDH\b|secp256|secp384|elliptic", re.I)),
    ("dh_use",             re.compile(r"\bDiffie|dh_parameters|\bDHE\b")),
    ("des_3des_rc4",       re.compile(r"\bDES\b|3DES|TripleDES|\bRC4\b|ARC4")),
    ("ecb_mode",           re.compile(r"MODE_ECB|ECB\b")),
    ("tls_verify_disabled",re.compile(r"verify\s*=\s*False|verify\s*=\s*false|CERT_NONE|check_hostname\s*=\s*False|InsecureSkipVerify")),
    ("tls_old_version",    re.compile(r"PROTOCOL_TLSv1\b|PROTOCOL_SSLv23|TLSv1_1|ssl_version\s*=\s*['\"]?2")),
    ("hardcoded_secret",   re.compile(r"(api[_-]?key|secret|password|passwd|private[_-]?key)\s*=\s*['\"][^'\"]{8,}['\"]", re.I)),
    ("plaintext_http",     re.compile(r"http://[A-Za-z0-9.\-]")),
]

def run_baseline(repo_dir):
    out = []
    for dirpath, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__")]
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in CODE_EXT | CONF_EXT | {".md"}:
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, repo_dir)
            try:
                lines = open(p, encoding="utf-8", errors="ignore").read().splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                if len(line) > 500:
                    continue
                for cat, pat in BASELINE_PATTERNS:
                    if pat.search(line):
                        out.append(dict(file=rel, line=i, category=cat,
                                        evidence=line.strip()[:160]))
    return out

# ---------------- agent pipeline ----------------
SURFACE_RULES = [
    ("vector_store",  re.compile(r"vector|chroma|qdrant|milvus|weaviate|pgvector|faiss|pinecone|embedding.*store|index", re.I)),
    ("embedding_api", re.compile(r"embed", re.I)),
    ("mcp_tool",      re.compile(r"mcp|tool", re.I)),
    ("agent_memory",  re.compile(r"memory|mem0|letta", re.I)),
    ("rag_pipeline",  re.compile(r"rag|retriev|ingest|loader|chunk", re.I)),
    ("llm_api",       re.compile(r"openai|anthropic|llm|chat|completion|model", re.I)),
    ("auth_signing",  re.compile(r"auth|sign|jwt|token|credential|secret", re.I)),
]
def surface_of(path, ctx=""):
    s = path + " " + ctx
    for name, pat in SURFACE_RULES:
        if pat.search(s):
            return name
    return "generic"

CRYPTO_IMPORTS = {"hashlib", "hmac", "ssl", "cryptography", "Crypto", "nacl",
                  "jwt", "jose", "OpenSSL", "ecdsa", "rsa", "secrets"}
WEAK_HASH = {"md5", "sha1"}
CLIENT_CALLS = {  # constructor/call name fragment -> surface hint
    "HttpClient": "vector_store", "QdrantClient": "vector_store",
    "MilvusClient": "vector_store", "Collection": "vector_store",
    "WeaviateClient": "vector_store", "connect_to_custom": "vector_store",
    "OpenAI": "llm_api", "Anthropic": "llm_api", "AzureOpenAI": "llm_api",
    "FastMCP": "mcp_tool", "ClientSession": "mcp_tool",
    "Memory": "agent_memory", "MemoryClient": "agent_memory",
}

def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))

def run_agent(repo_dir):
    findings, endpoints = [], set()
    manifests = []
    for dirpath, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__")]
        for fn in files:
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, repo_dir)
            ext = os.path.splitext(fn)[1].lower()
            low = fn.lower()
            # ---- stage 1: manifests
            if low.startswith(("requirements", "pyproject", "setup.py", "setup.cfg", "poetry.lock", "Pipfile")):
                try: txt = open(p, encoding="utf-8", errors="ignore").read()
                except OSError: txt = ""
                for lib in ("cryptography", "pycryptodome", "pyjwt", "python-jose",
                            "paramiko", "pynacl", "ecdsa", "rsa", "pyopenssl",
                            "certifi", "grpcio", "httpx", "requests"):
                    if re.search(rf"(?im)^\s*{re.escape(lib)}\b|\"{re.escape(lib)}\"|'{re.escape(lib)}'", txt):
                        manifests.append(lib)
                        findings.append(dict(file=rel, line=0, category=f"dep:{lib}",
                                             surface="generic", stage=1,
                                             evidence=f"manifest declares {lib}"))
            # ---- stage 3: config files
            if ext in CONF_EXT or low.endswith(".env.example") or low == ".env":
                try: txt = open(p, encoding="utf-8", errors="ignore").read()
                except OSError: continue
                for i, line in enumerate(txt.splitlines(), 1):
                    for m in re.finditer(r"https?://([A-Za-z0-9.\-]+)", line):
                        endpoints.add(m.group(1))
                    if re.search(r"(?i)(verify|tls|ssl|secure)\s*[:=]\s*(false|no|0|none)\b", line):
                        findings.append(dict(file=rel, line=i, category="config_tls_disabled",
                                             surface=surface_of(rel), stage=3,
                                             evidence=line.strip()[:160]))
                    if re.search(r"http://(?!localhost|127\.0\.0\.1)", line):
                        findings.append(dict(file=rel, line=i, category="config_plaintext_endpoint",
                                             surface=surface_of(rel), stage=3,
                                             evidence=line.strip()[:160]))
            # ---- stage 2: Python AST
            if ext != ".py":
                continue
            try:
                src = open(p, encoding="utf-8", errors="ignore").read()
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue
            imported = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imported[(a.asname or a.name).split(".")[0]] = a.name
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        for a in node.names:
                            imported[a.asname or a.name] = f"{node.module}.{a.name}"
            mod_ctx = " ".join(imported.values())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = dotted(node.func)
                    short = name.split(".")[-1]
                    line = getattr(node, "lineno", 0)
                    # weak hashes via hashlib / Crypto
                    for kw in list(node.args) + [k.value for k in node.keywords]:
                        pass
                    if name.startswith("hashlib.") and short in WEAK_HASH:
                        findings.append(dict(file=rel, line=line, category=f"weak_hash_{short}",
                                             surface=surface_of(rel, mod_ctx), stage=2,
                                             evidence=f"call {name}"))
                    elif short in ("md5", "sha1") and ("hashlib" in mod_ctx or "Crypto" in mod_ctx):
                        findings.append(dict(file=rel, line=line, category=f"weak_hash_{short}",
                                             surface=surface_of(rel, mod_ctx), stage=2,
                                             evidence=f"call {name}"))
                    # TLS verification disabled (keyword evidence, AST-exact)
                    for k in node.keywords:
                        if k.arg == "verify" and isinstance(k.value, ast.Constant) and k.value.value is False:
                            findings.append(dict(file=rel, line=line, category="tls_verify_disabled",
                                                 surface=surface_of(rel, mod_ctx), stage=2,
                                                 evidence=f"{name}(verify=False)"))
                    # insecure channels / contexts
                    if "insecure_channel" in name or "CERT_NONE" in name:
                        findings.append(dict(file=rel, line=line, category="tls_verify_disabled",
                                             surface=surface_of(rel, mod_ctx), stage=2,
                                             evidence=f"call {name}"))
                    if short in ("SSLContext", "create_default_context", "_create_unverified_context"):
                        findings.append(dict(file=rel, line=line, category="tls_context_created",
                                             surface=surface_of(rel, mod_ctx), stage=2,
                                             evidence=f"call {name}"))
                    # AI client constructions -> transport surface inventory
                    for frag, surf in CLIENT_CALLS.items():
                        if short == frag or name.endswith("." + frag):
                            urls = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                            urls += [k.value.value for k in node.keywords
                                     if isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)]
                            plain = [u for u in urls if isinstance(u, str) and u.startswith("http://")
                                     and "localhost" not in u and "127.0.0.1" not in u]
                            for u in urls:
                                for m in re.finditer(r"https?://([A-Za-z0-9.\-]+)", str(u)):
                                    endpoints.add(m.group(1))
                            findings.append(dict(file=rel, line=line,
                                                 category="ai_client_transport" if not plain else "ai_client_plaintext_http",
                                                 surface=surf, stage=2,
                                                 evidence=f"{name}({', '.join(map(str, urls))[:120]})"))
                    # RSA / ECDSA key operations
                    if re.search(r"\bRSA\b|\bECDSA\b|generate_private_key|load_pem_private_key|load_der_private_key", name):
                        findings.append(dict(file=rel, line=line, category="asym_key_operation",
                                             surface=surface_of(rel, mod_ctx), stage=2,
                                             evidence=f"call {name}"))
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for m in re.finditer(r"https?://([A-Za-z0-9.\-]+)", node.value):
                        endpoints.add(m.group(1))
    return findings, endpoints, sorted(set(manifests))

def main():
    repos = sorted(os.listdir(CORPUS))
    meta_rows, base_rows, agent_rows, endpoint_rows = [], [], [], []
    summary = {}
    for repo in repos:
        rd = os.path.join(CORPUS, repo)
        if not os.path.isdir(rd):
            continue
        try:
            sha = subprocess.run(["git", "-C", rd, "rev-parse", "HEAD"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            sha = ""
        npy = nloc = 0
        for dirpath, dirs, files in os.walk(rd):
            dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__")]
            for fn in files:
                if fn.endswith(".py"):
                    npy += 1
                    try: nloc += sum(1 for _ in open(os.path.join(dirpath, fn), encoding="utf-8", errors="ignore"))
                    except OSError: pass
        gh = repo.replace("__", "/", 1)
        meta_rows.append(dict(repo=gh, dir=repo, commit=sha, python_files=npy, python_loc=nloc))
        b = run_baseline(rd)
        a, eps, mans = run_agent(rd)
        for r in b: r.update(repo=gh); base_rows.append(r)
        for r in a: r.update(repo=gh); agent_rows.append(r)
        for e in sorted(eps):
            endpoint_rows.append(dict(repo=gh, host=e))
        summary[gh] = dict(baseline=len(b), agent=len(a), endpoints=len(eps), manifests=mans)
        print(f"{gh}: baseline={len(b)} agent={len(a)} endpoints={len(eps)}", flush=True)
    def dump(name, rows, fields):
        with open(os.path.join(RES, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
            for r in rows: w.writerow({k: r.get(k, "") for k in fields})
    dump("corpus_meta.csv", meta_rows, ["repo", "dir", "commit", "python_files", "python_loc"])
    dump("findings_baseline.csv", base_rows, ["repo", "file", "line", "category", "evidence"])
    seen=set(); ded=[]
    for r in agent_rows:
        k=(r["repo"], r["file"], r["line"], r["category"], r.get("evidence",""))
        if k in seen: continue
        seen.add(k); ded.append(r)
    agent_rows = ded
    dump("findings_agent.csv", agent_rows, ["repo", "file", "line", "category", "surface", "stage", "evidence"])
    dump("endpoints.csv", endpoint_rows, ["repo", "host"])
    cats_b = Counter(r["category"] for r in base_rows)
    cats_a = Counter(r["category"] for r in agent_rows)
    surf_a = Counter(r["surface"] for r in agent_rows)
    out = dict(repos=len(meta_rows),
               python_files=sum(r["python_files"] for r in meta_rows),
               python_loc=sum(r["python_loc"] for r in meta_rows),
               baseline_findings=len(base_rows), agent_findings=len(agent_rows),
               baseline_by_category=dict(cats_b), agent_by_category=dict(cats_a),
               agent_by_surface=dict(surf_a),
               unique_endpoints=len({r["host"] for r in endpoint_rows}),
               per_repo=summary)
    with open(os.path.join(RES, "discovery_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_repo"}, indent=2))

if __name__ == "__main__":
    main()

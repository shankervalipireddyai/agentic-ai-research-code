"""Paper 31 — Experiment C task harvest.

Tasks are REAL vulnerable code excerpts taken from the Experiment A corpus
(the cloned public repos), extracted as the enclosing function of a real
scanner finding (AST), or a 25-line window when no function encloses it.
Four migration task types:
  H  weak hash (md5/sha1)            -> migrate to SHA-256
  V  TLS verification disabled       -> restore verification
  P  plaintext http endpoint         -> move to https
  S  classical signing (Ed/RSA/ECDSA)-> migrate new-artefact signing to ML-DSA-65
Output: results/remediation_tasks.json (with full provenance per task:
repo, file, line, category, original finding evidence).
"""
import ast, csv, json, os, re

CORPUS = "/home/hatch/workspace/.p31_corpus"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

def enclosing_function(src, lineno):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= lineno <= end:
                if best is None or node.lineno > best.lineno:
                    best = node
    if best is None:
        return None
    lines = src.splitlines()
    return "\n".join(lines[best.lineno - 1:best.end_lineno])

def window(src, lineno, half=12):
    lines = src.splitlines()
    return "\n".join(lines[max(0, lineno - half - 1):lineno + half])

def load_findings(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

def main(per_type=5):
    tasks, seen_files = [], set()
    agent = load_findings("findings_agent.csv")
    base = load_findings("findings_baseline.csv")
    def repo_dir(repo):
        return os.path.join(CORPUS, repo.replace("/", "__", 1))
    def add(ttype, repo, rel, line, category):
        key = (ttype, repo, rel)
        if key in seen_files or len([t for t in tasks if t["type"] == ttype]) >= per_type:
            return
        if len([t for t in tasks if t["type"] == ttype and t["repo"] == repo]) >= 2:
            return
        p = os.path.join(repo_dir(repo), rel)
        if not os.path.exists(p) or not rel.endswith(".py"):
            return
        src = open(p, encoding="utf-8", errors="ignore").read()
        snip = enclosing_function(src, int(line)) or window(src, int(line))
        if not snip or len(snip) < 80 or len(snip) > 3500:
            return
        seen_files.add(key)
        seen_files.add((repo, rel))
        tasks.append(dict(task_id=f"{ttype}-{len([t for t in tasks if t['type']==ttype])+1}",
                          type=ttype, repo=repo, file=rel, line=int(line),
                          category=category, snippet=snip))
    for r in agent:
        if r["category"] in ("weak_hash_md5", "weak_hash_sha1"):
            add("H", r["repo"], r["file"], r["line"], r["category"])
    for r in agent:
        if r["category"] == "tls_verify_disabled":
            add("V", r["repo"], r["file"], r["line"], r["category"])
    # P: baseline plaintext-http findings inside real Python code (not tests/docs)
    for r in base:
        if r["category"] != "plaintext_http" or not r["file"].endswith(".py"):
            continue
        low = r["file"].lower()
        if any(s in low for s in ("test", "doc", "example", "mock")):
            continue
        if "localhost" in r["evidence"] or "127.0.0.1" in r["evidence"]:
            continue
        add("P", r["repo"], r["file"], r["line"], "plaintext_http_endpoint")
    # S: direct corpus search — functions that sign with a classical scheme
    import glob as _glob
    for rd in sorted(os.listdir(CORPUS)):
        full = os.path.join(CORPUS, rd)
        if not os.path.isdir(full):
            continue
        gh = rd.replace("__", "/", 1)
        for p in _glob.glob(os.path.join(full, "**", "*.py"), recursive=True):
            rel = os.path.relpath(p, full)
            low = rel.lower()
            if any(s in low for s in ("test", "example", "doc")):
                continue
            try:
                src = open(p, encoding="utf-8", errors="ignore").read()
                tree = ast.parse(src)
            except Exception:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    seg = ast.get_source_segment(src, node) or ""
                    if ".sign(" in seg and re.search(r"Ed25519|ECDSA|RSA|private_key\.sign|signer\.sign", seg) \
                       and 80 <= len(seg) <= 3500:
                        add("S", gh, rel, node.lineno, "classical_signing")
                        break
    with open(os.path.join(RES, "remediation_tasks.json"), "w") as fh:
        json.dump(tasks, fh, indent=2)
    from collections import Counter
    print(Counter(t["type"] for t in tasks), "total", len(tasks))
    for t in tasks:
        print(t["task_id"], t["repo"], t["file"], t["line"], t["category"])

if __name__ == "__main__":
    main()

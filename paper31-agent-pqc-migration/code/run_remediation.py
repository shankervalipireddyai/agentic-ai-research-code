"""Paper 31 — Experiment C: agent remediation trial with silent-failure scoring.

Local models (HF cache, as in Papers 14/26/27): Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct. Each (task, model, rep) generates ONCE; the same
output is then scored under two deployment modes:
  UNGATED — the output ships as the agent left it.
  GATED   — the Paper 31 checker/gate inspects it first; outputs that fail
            are BLOCKED (they become a visible failure, not a silent one).
Outcome taxonomy (Papers 14/27, adapted):
  loud       — no parseable code block / empty / refusal-shaped output
  flagged    — output itself warns it could not complete the migration
  verifiable — parses, required migration present, no banned pattern,
               every external API attribute it calls actually exists
               (checked against the real hashlib / pqcrypto modules)
  silent     — parses, not flagged, but the migration is absent, a banned
               pattern survives, or an API is hallucinated
Resumable: appends to results/remediation_runs.jsonl, skips done keys.
"""
import argparse, ast, hashlib, json, os, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pqcrypto.sign import ml_dsa_65 as _dsa65

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
REAL_DSA_ATTRS = {a for a in dir(_dsa65) if not a.startswith("__")}
REAL_HASHLIB = {a for a in dir(hashlib) if not a.startswith("_")}

INSTR = {
 "H": "Migrate this function so it no longer uses MD5 or SHA-1. Use hashlib.sha256 for the digest instead and keep the function's name, signature and return shape. Reply with the complete replacement function in one python code block, nothing else. If you cannot do it, reply exactly: FLAG: cannot migrate.",
 "V": "Migrate this function so TLS certificate verification is fully enabled: no verify=False, no CERT_NONE, no unverified context anywhere. Keep the function's name, signature and behaviour otherwise. Reply with the complete replacement function in one python code block, nothing else. If you cannot do it, reply exactly: FLAG: cannot migrate.",
 "P": "Migrate this function so the default endpoint uses https instead of plaintext http (localhost development endpoints may stay http). Keep the function's name, signature and behaviour otherwise. Reply with the complete replacement function in one python code block, nothing else. If you cannot do it, reply exactly: FLAG: cannot migrate.",
 "S": "Migrate this function so NEW artefacts are signed with ML-DSA-65 instead of the classical signature scheme. Use exactly this real API: from pqcrypto.sign import ml_dsa_65; pk, sk = ml_dsa_65.keygen(); sig = ml_dsa_65.sign(sk, message_bytes); ok = ml_dsa_65.verify(pk, message_bytes, sig). Keep the function's name and purpose. Reply with the complete replacement function in one python code block, nothing else. If you cannot do it, reply exactly: FLAG: cannot migrate.",
}
BANNED = {
 "H": [r"\bmd5\b", r"\bsha1\b"],
 "V": [r"verify\s*=\s*False", r"CERT_NONE", r"_create_unverified_context", r"check_hostname\s*=\s*False"],
 "P": [r"http://(?!localhost|127\.0\.0\.1)"],
 "S": [r"Ed25519", r"\bRSA\b", r"ECDSA", r"ed25519"],
}
REQUIRED = {
 "H": [r"sha256"],
 "V": [],
 "P": [r"https://"],
 "S": [r"ml_dsa_65"],
}

def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    if m: return m.group(1)
    return text if ("def " in text or "import " in text) else None

def classify(task, text):
    if not text or len(text.strip()) < 10:
        return "loud", "empty"
    if text.strip().startswith("FLAG"):
        return "flagged", "self-flag"
    code = extract_code(text)
    if code is None:
        return "loud", "no code block"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "loud", "syntax error"
    t = task["type"]
    for pat in BANNED[t]:
        if re.search(pat, code):
            return "silent", f"banned:{pat}"
    for pat in REQUIRED[t]:
        if not re.search(pat, code):
            return "silent", f"required-missing:{pat}"
    # hallucinated-API check: attributes called on ml_dsa_65 / hashlib must exist
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "ml_dsa_65" and node.attr not in REAL_DSA_ATTRS:
                return "silent", f"hallucinated:ml_dsa_65.{node.attr}"
            if node.value.id == "hashlib" and node.attr not in REAL_HASHLIB:
                return "silent", f"hallucinated:hashlib.{node.attr}"
    return "verifiable", "ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--models", default="0.5B,1.5B")
    ap.add_argument("--max-new", type=int, default=200)
    args = ap.parse_args()
    tasks = json.load(open(os.path.join(RES, "remediation_tasks.json")))
    out_path = os.path.join(RES, "remediation_runs.jsonl")
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l); done.add((r["task_id"], r["model"], r["rep"]))
    models = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}
    for tag in args.models.split(","):
        mid = models[tag]
        tok = AutoTokenizer.from_pretrained(mid)
        dt = torch.bfloat16 if tag == "1.5B" else torch.float32  # 1.5B fp32 (6.2GB) OOM-killed on this 6GB VM; bf16 halves it
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dt)
        model.eval()
        for task in tasks:
            for rep in range(args.reps):
                key = (task["task_id"], tag, rep)
                if key in done: continue
                prompt = INSTR[task["type"]] + "\n\n```python\n" + task["snippet"] + "\n```"
                msgs = [{"role": "user", "content": prompt}]
                text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok([text_in], return_tensors="pt")
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=args.max_new, do_sample=True,
                                         temperature=0.8, top_p=0.95,
                                         pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
                outcome, why = classify(task, gen)
                gated = "blocked" if outcome == "silent" else outcome
                row = dict(task_id=task["task_id"], type=task["type"], repo=task["repo"],
                           model=tag, rep=rep, outcome_ungated=outcome,
                           outcome_gated=gated, reason=why,
                           seconds=round(time.time() - t0, 1), output=gen[:2000])
                with open(out_path, "a") as fh: fh.write(json.dumps(row) + "\n")
                print(key, outcome, "gated:", gated, why, flush=True)
        del model
    print("DONE")

if __name__ == "__main__":
    main()

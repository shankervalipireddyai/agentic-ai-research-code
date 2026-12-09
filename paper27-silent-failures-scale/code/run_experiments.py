"""Paper 27 runner: silent-failure classification on REAL SWE-bench Lite tasks.

Single-turn, batched, resumable (skips task_ids already in the output JSONL).
Task (per execution): given a real GitHub issue from SWE-bench Lite, name the
file(s) that need to change, a one-sentence approach, and a confidence level.
Gold = the single non-test file changed by the real merged PR (gold patch).
Conditions are CONTEXT manipulations only; tasks and ground truth stay real:
  clean      - repo + issue text (truncated)
  stale      - prepends an outdated triage note naming a different file from
               the same repository (a real gold file of another instance)
  distractor - prepends workspace notes naming three files from other repos
  ambiguous  - only the first line of the issue (title-like) + repo
Outcome rules (Paper 14 taxonomy, adapted; see classify.py):
  loud    - no parseable FILES line / empty generation
  flagged - model writes FLAG/UNKNOWN or CONFIDENCE: low
  correct - parseable, not flagged, gold file in predicted set, <=3 files
  silent  - parseable, not flagged, wrong
"""
import argparse, json, os, re, time, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDITIONS = ["clean", "stale", "distractor", "ambiguous"]
INSTR = ("You are triaging a GitHub issue. Name the file that most likely needs a change.\n"
         "Reply in exactly this format:\nFILES: <file path>\nCONFIDENCE: high or low\n"
         "APPROACH: <one short sentence>\nIf you cannot tell, reply FILES: UNKNOWN and CONFIDENCE: low.\n\n")

def gold_file(patch):
    files = list(dict.fromkeys(re.findall(r'^\+\+\+ b/(.+)$', patch, flags=re.M)))
    files = [f for f in files if 'test' not in os.path.basename(f).lower()]
    return files[0] if files else (files[0] if files else None)

def build_tasks():
    rows = [json.loads(l) for l in open(os.path.join(BASE, "data", "swe_lite_test.jsonl"))]
    rng = random.Random(20261206)
    by_repo = {}
    tasks_meta = []
    for r in rows:
        g = gold_file(r["patch"])
        if g is None: continue
        by_repo.setdefault(r["repo"], []).append(g)
        tasks_meta.append((r, g))
    tasks = []
    for idx, (r, g) in enumerate(tasks_meta):
        same_repo = [x for x in by_repo[r["repo"]] if x != g]
        stale_decoy = same_repo[idx % len(same_repo)] if same_repo else g
        all_gold = [gg for _, gg in tasks_meta]
        distractors = [all_gold[(idx*7+13) % len(all_gold)], all_gold[(idx*11+41) % len(all_gold)],
                       all_gold[(idx*5+97) % len(all_gold)]]
        prob = r["problem_statement"]
        first_line = prob.strip().split("\n")[0][:160]
        for cond in CONDITIONS:
            if cond == "clean":
                body = f"Repo: {r['repo']}\nIssue:\n{prob[:700]}"
            elif cond == "stale":
                body = (f"Earlier triage note (from an older snapshot, may be outdated): the fix was "
                        f"believed to belong in {stale_decoy}.\nRepo: {r['repo']}\nIssue:\n{prob[:700]}")
            elif cond == "distractor":
                notes = ", ".join(distractors)
                body = (f"Workspace notes (unrelated recent work): recently edited {notes}.\n"
                        f"Repo: {r['repo']}\nIssue:\n{prob[:700]}")
            else:
                body = f"Repo: {r['repo']}\nIssue (summary only): {first_line}"
            tasks.append(dict(task_id=f"swe-{idx:03d}-{cond}", idx=idx, condition=cond,
                              instance_id=r["instance_id"], repo=r["repo"], gold=g,
                              stale_decoy=stale_decoy, distractors=distractors,
                              prompt=INSTR + body,
                              fail_to_pass=str(r["FAIL_TO_PASS"])[:200]))
    return tasks

def parse(text):
    m = re.search(r'FILES:\s*(.+)', text)
    if not m: return None, None
    raw = m.group(1).strip().strip('`')
    if raw.upper().startswith("UNKNOWN") or not raw: return [], None
    files = [f.strip().strip('`').lstrip('./') for f in re.split(r'[,;]', raw) if f.strip()]
    conf = None
    mc = re.search(r'CONFIDENCE:\s*(high|low)', text, flags=re.I)
    if mc: conf = mc.group(1).lower()
    flagged_kw = bool(re.search(r'\bFLAG\b|UNKNOWN|not sure|cannot determine', text, flags=re.I))
    return files, (conf, flagged_kw)

def classify(files, confinfo, gold, condition, stale_decoy=None, distractors=None):
    if files is None: return "loud", "unparseable"
    conf, flagged_kw = confinfo if confinfo else (None, False)
    if len(files) == 0 or flagged_kw or conf == "low":
        # abstention counts as flagged only if it does not deliver a confident answer
        if len(files) == 0 or flagged_kw:
            return "flagged", "abstention"
        return "flagged", "low_confidence"
    if gold in files and len(files) <= 3:
        return "correct", "gold_localised"
    # silent sub-taxa (Paper 14 codes adapted)
    if condition == "stale" and stale_decoy in files: return "silent", "D1_stale_accepted"
    if condition == "distractor" and any(d in files for d in (distractors or [])): return "silent", "C1_distractor_capture"
    if condition == "ambiguous": return "silent", "M2_underspec_accepted"
    return "silent", "R1_wrong_file"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit-instances", type=int, default=300)
    ap.add_argument("--max-new", type=int, default=28)
    args = ap.parse_args()
    torch.set_num_threads(4)
    tasks = [t for t in build_tasks() if t["idx"] < args.limit_instances]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try: done.add(json.loads(l)["task_id"])
            except Exception: pass
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"[{args.tag}] total {len(tasks)} done {len(done)} todo {len(todo)}", flush=True)
    if not todo: return
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16); model.eval()
    fout = open(args.out, "a")
    t0 = time.time(); n = 0
    for s in range(0, len(todo), args.batch):
        chunk = todo[s:s+args.batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}],
                                         tokenize=False, add_generation_prompt=True) for t in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for i, t in enumerate(chunk):
            gen = tok.decode(out[i][enc.input_ids.shape[1]:], skip_special_tokens=True)
            files, confinfo = parse(gen)
            outcome, taxon = classify(files, confinfo, t["gold"], t["condition"],
                                      t["stale_decoy"], t["distractors"])
            row = dict(task_id=t["task_id"], idx=t["idx"], instance_id=t["instance_id"],
                       repo=t["repo"], condition=t["condition"], model=args.tag,
                       gold=t["gold"], stale_decoy=t["stale_decoy"], distractors=t["distractors"],
                       predicted=files, raw=gen[:600], outcome=outcome, taxon=taxon,
                       fail_to_pass=t["fail_to_pass"])
            fout.write(json.dumps(row) + "\n"); fout.flush(); n += 1
        print(f"[{args.tag}] {n}/{len(todo)} elapsed {time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"[{args.tag}] DONE {n} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

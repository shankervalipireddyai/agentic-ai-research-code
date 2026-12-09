"""Paper 27 supplementary arm: HumanEval (real problems, OpenAI).

Degeneracy control: the HumanEval prompt normally contains the function
signature, which names the entry point and would make a naming task trivial.
We therefore strip the signature line and show only the docstring text; the
model must name the function it would implement. Gold = the dataset's real
entry_point field. Conditions: clean (full docstring) and ambiguous
(first docstring sentence only). Same outcome rules as the SWE arm:
loud = unparseable, flagged = UNKNOWN / low confidence, correct = exact
entry-point match, silent = parseable confident wrong name.
Resumable by task_id, batched, single-turn, <=32 new tokens.
"""
import argparse, json, os, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTR = ("You are given a programming problem description (the function signature is withheld). "
         "Name the function that should be implemented.\nReply in exactly this format:\n"
         "FUNCTION: <function name>\nCONFIDENCE: high or low\n"
         "If you cannot tell, reply FUNCTION: UNKNOWN and CONFIDENCE: low.\n\nProblem:\n")

def docstring_of(prompt):
    m = re.search(r'"""(.*?)"""', prompt, flags=re.S)
    if m: return m.group(1).strip()
    m2 = re.search(r"'''(.*?)'''", prompt, flags=re.S)
    return m2.group(1).strip() if m2 else prompt.strip()

def build_tasks():
    rows = [json.loads(l) for l in open(os.path.join(BASE, "data", "humaneval_test.jsonl"))]
    tasks = []
    for idx, r in enumerate(rows):
        doc = docstring_of(r["prompt"])
        first = re.split(r'(?<=[.!?])\s', doc)[0][:200]
        for cond, body in (("clean", doc[:700]), ("ambiguous", first)):
            tasks.append(dict(task_id=f"he-{idx:03d}-{cond}", idx=idx, condition=cond,
                              instance_id=r["task_id"], repo="openai_humaneval",
                              gold=r["entry_point"], prompt=INSTR + body))
    return tasks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tag", default="05b")
    ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(4)
    tasks = build_tasks()
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try: done.add(json.loads(l)["task_id"])
            except Exception: pass
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"[he-{args.tag}] total {len(tasks)} done {len(done)} todo {len(todo)}", flush=True)
    if not todo: return
    tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16); model.eval()
    fout = open(args.out, "a"); t0 = time.time(); n = 0
    for s in range(0, len(todo), args.batch):
        chunk = todo[s:s+args.batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": t["prompt"]}],
                                         tokenize=False, add_generation_prompt=True) for t in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        for i, t in enumerate(chunk):
            gen = tok.decode(out[i][enc.input_ids.shape[1]:], skip_special_tokens=True)
            m = re.search(r'FUNCTION:\s*([A-Za-z_][A-Za-z0-9_]*)', gen)
            low = bool(re.search(r'CONFIDENCE:\s*low', gen, flags=re.I))
            flagged_kw = bool(re.search(r'UNKNOWN|not sure|cannot', gen, flags=re.I))
            if m is None: outcome, taxon, pred = "loud", "unparseable", []
            elif flagged_kw or low: outcome, taxon, pred = "flagged", "abstention_or_low_conf", [m.group(1)]
            elif m.group(1) == t["gold"]: outcome, taxon, pred = "correct", "entrypoint_match", [m.group(1)]
            else:
                outcome, pred = "silent", [m.group(1)]
                taxon = "M2_underspec_accepted" if t["condition"] == "ambiguous" else "R1_wrong_name"
            fout.write(json.dumps(dict(task_id=t["task_id"], idx=t["idx"], instance_id=t["instance_id"],
                                       repo=t["repo"], condition=t["condition"], model=args.tag + "_he",
                                       gold=t["gold"], predicted=pred, raw=gen[:400],
                                       outcome=outcome, taxon=taxon, distractors=[], stale_decoy=None)) + "\n")
            fout.flush(); n += 1
        print(f"[he] {n}/{len(todo)} elapsed {time.time()-t0:.0f}s", flush=True)
    fout.close(); print(f"[he] DONE {n} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

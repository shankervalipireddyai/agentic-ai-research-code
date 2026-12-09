"""Cheap trace detectors for Paper 27 (Paper 14 analogues, adapted).

Detectors use only the execution trace (prompt-visible information + the
model's own output), never the gold label, except where stated:
  schema      - predicted set is a single syntactically valid .py path
                (no spaces, no prose, <=1 file for this task format);
                flag = schema violation present in a parseable answer.
  plaus       - plausibility: every predicted path ends in .py, has >=2
                path components, and is not a test file (the task asks for
                the file to change, and gold patches in Lite are non-test);
                flag = any predicted path violates this.
  mention     - self-audit analogue: the predicted file's module stem (or a
                distinctive component) appears in the issue text or in the
                context notes shown to the model; flag = no predicted file
                is mentioned anywhere in what the model saw. This recomputes
                the answer's grounding from the trace, as Paper 14's
                self-audit recomputed the formula from received values.
  any         - union of the three flags.
Detection rate = fraction of silent failures flagged. False-positive rate =
fraction of correct executions flagged. Computed in analysis.py from the
per-row detector columns written here.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_experiments import build_tasks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prompts = {t["task_id"]: t["prompt"] for t in build_tasks()}
    rows = [json.loads(l) for l in open(args.raw)]
    with open(args.out, "w") as f:
        for r in rows:
            pred = r.get("predicted") or []
            prompt = prompts.get(r["task_id"], "")
            schema_bad = bool(pred) and (len(pred) != 1 or any((" " in p or not p.endswith(".py")) for p in pred))
            plaus_bad = bool(pred) and any((not p.endswith(".py") or p.count("/") < 1
                                            or "test" in os.path.basename(p).lower()) for p in pred)
            def mentioned(p):
                parts = [x for x in re.split(r'[/.]', p) if len(x) >= 4 and x not in ("py",)]
                return any(x in prompt for x in parts) if parts else False
            mention_bad = bool(pred) and not any(mentioned(p) for p in pred)
            r2 = dict(task_id=r["task_id"], condition=r["condition"], model=r["model"],
                      outcome=r["outcome"], taxon=r["taxon"],
                      det_schema=int(schema_bad), det_plaus=int(plaus_bad),
                      det_mention=int(mention_bad),
                      det_any=int(schema_bad or plaus_bad or mention_bad))
            f.write(json.dumps(r2) + "\n")
    print("wrote", args.out, len(rows))

if __name__ == "__main__":
    main()

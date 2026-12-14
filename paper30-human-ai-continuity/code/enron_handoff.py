#!/usr/bin/env python
"""Paper 30, Arm 2: handoff context recovery on the real Enron email corpus
(corbt/enron-emails mirror of the CMU Enron corpus, ~517k real messages).

Threads are reconstructed by normalised subject. For each thread the
"decision owner" ground truth is the sender of the final message and the
"decision terms" are the top TF-IDF terms of the final message. We compare
what a receiving reviewer can recover from (i) the full prior thread history
vs (ii) only the first message (a summary-style handoff note).

Also writes a hand-check sample of 25 threads (results/enron_sample_threads
.txt + results/enron_sample_template.csv) for the manual proxy validation
described in the paper; the coded file is results/enron_sample_coded.csv.
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
RES.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261206)

WORD = re.compile(r"[a-z][a-z0-9]{2,}")


def norm_subject(s):
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = re.sub(r"^(re|fwd|fw)\s*:\s*", "", s)
    s = re.sub(r"^(re|fwd|fw)\s*:\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    t0 = time.time()
    frames = []
    for i in range(3):
        f = BASE / "data" / f"enron_train-0000{i}-of-00003.parquet"
        frames.append(pd.read_parquet(f, columns=["subject", "from", "date",
                                                  "body"]))
    df = pd.concat(frames, ignore_index=True)
    del frames
    total_messages = len(df)
    df["nsubj"] = df["subject"].map(norm_subject)
    df = df[df["nsubj"] != ""]
    df = df.sort_values("date", kind="stable")
    print(f"corpus={total_messages} with_subject={len(df)}", flush=True)

    threads = []
    for subj, g in df.groupby("nsubj", sort=False):
        if len(g) < 4:
            continue
        senders = g["from"].astype(str).tolist()
        if len(set(senders)) < 2:
            continue
        bodies = [b if isinstance(b, str) else "" for b in g["body"]]
        threads.append(dict(subject=subj, senders=senders, bodies=bodies))
    del df
    msgs_in_threads = sum(len(t["senders"]) for t in threads)
    print(f"threads={len(threads)} messages_in_threads={msgs_in_threads}",
          flush=True)

    # Decision terms: TF-IDF over final messages, fit on a sample for speed.
    finals = [t["bodies"][-1] for t in threads]
    vec = TfidfVectorizer(token_pattern=r"[a-z][a-z0-9]{2,}", max_features=20000,
                          stop_words="english")
    sample_idx = RNG.choice(len(finals), size=min(20000, len(finals)),
                            replace=False)
    vec.fit([finals[i] for i in sample_idx])
    vocab = set(vec.get_feature_names_out())

    def top_terms(text, k=5):
        tf = Counter(w for w in WORD.findall(text.lower()) if w in vocab)
        return [w for w, _ in tf.most_common(k)]

    rows = []
    sample_pool = []
    for t in threads:
        senders, bodies = t["senders"], t["bodies"]
        owner = senders[-1]
        terms = top_terms(bodies[-1])
        if not terms:
            continue
        hist_senders = senders[:-1]
        pred_full = Counter(hist_senders).most_common(1)[0][0]
        pred_sum = senders[0]
        hist_text = " ".join(bodies[:-1]).lower()
        sum_text = bodies[0].lower()
        rows.append(dict(
            subject=t["subject"][:120],
            n_messages=len(senders),
            owner_correct_full=int(pred_full == owner),
            owner_correct_summary=int(pred_sum == owner),
            term_recovery_full=float(np.mean([w in hist_text for w in terms])),
            term_recovery_summary=float(np.mean([w in sum_text for w in terms])),
        ))
        if len(bodies[-1]) > 200:
            sample_pool.append(t)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "enron_threads.csv", index=False)

    # Hand-check sample: 25 threads, final message printed in full.
    pick = RNG.choice(len(sample_pool), size=25, replace=False)
    lines, tmpl = [], []
    for n, i in enumerate(pick):
        t = sample_pool[int(i)]
        lines.append(f"===== SAMPLE {n} | subject: {t['subject']} | "
                     f"messages: {len(t['senders'])} | "
                     f"final sender: {t['senders'][-1]}")
        lines.append("--- final message body ---")
        lines.append(t["bodies"][-1][:3000])
        lines.append("")
        tmpl.append(dict(sample=n, subject=t["subject"][:120],
                         final_sender=t["senders"][-1],
                         states_or_confirms_decision=""))
    (RES / "enron_sample_threads.txt").write_text("\n".join(lines))
    pd.DataFrame(tmpl).to_csv(RES / "enron_sample_template.csv", index=False)

    numbers = dict(
        corpus_messages_total=int(total_messages),
        messages_in_analysed_threads=int(msgs_in_threads),
        threads_analysed=int(len(out)),
        owner_accuracy_full_history=float(out["owner_correct_full"].mean()),
        owner_accuracy_summary_only=float(out["owner_correct_summary"].mean()),
        term_recovery_full_history=float(out["term_recovery_full"].mean()),
        term_recovery_summary_only=float(out["term_recovery_summary"].mean()),
        mean_thread_length=float(out["n_messages"].mean()),
        runtime_seconds=round(time.time() - t0, 1),
    )
    with open(RES / "enron_numbers.json", "w") as f:
        json.dump(numbers, f, indent=2)
    print(numbers)


if __name__ == "__main__":
    main()

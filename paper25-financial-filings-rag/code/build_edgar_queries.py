#!/usr/bin/env python3
"""Derive EDGAR evaluation queries ONLY from real filing content. Two families:

S (section-targeted): one query per (filing, Item section) with >=5 section-aware
chunks. Query text = "<Company> <form> <report year> <Item title>".
Gold (per chunking) = every chunk of that filing whose recorded section equals
the target section (binary relevance). This tests whether a retriever can route
a topical, section-level information need to the right part of a filing.

F (factoid hold-out): sentences are taken verbatim from real section-aware chunks.
A sentence qualifies if it has 10-40 words and contains exactly one monetary or
percentage figure (regex). The query is the filing's company name + form + report
year + the sentence with the figure REMOVED. Gold (per chunking) = chunks whose
word span [w0,w1) covers the sentence's word position in that filing (located by
word offsets, so the mapping is exact for both chunkings). The figure itself is
never in the query; the retriever must match the surrounding real context.
Sampling: deterministic, at most 12 factoid queries per filing, at least 400
words of filing text between successive picks where possible.
"""
import gzip, json, pathlib, re, random
BASE = pathlib.Path(__file__).resolve().parent.parent
FIG = re.compile(r"(\$\s?[\d,]+(?:\.\d+)?\s?(?:million|billion|trillion)?|[\d,]+(?:\.\d+)?\s?%)")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def load(name):
    with gzip.open(BASE/"data"/f"edgar_chunks_{name}.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]

def main():
    sect = load("section"); fixed = load("fixed")
    rng = random.Random(20261206)
    # index chunks by (accession) for span lookup
    from collections import defaultdict
    by_acc_s, by_acc_f = defaultdict(list), defaultdict(list)
    for i, c in enumerate(sect): by_acc_s[c["accession"]].append(i)
    for i, c in enumerate(fixed): by_acc_f[c["accession"]].append(i)
    # --- Section queries ---
    groups = {}
    for i, c in enumerate(sect):
        groups.setdefault((c["accession"], c["section"]), []).append(i)
    s_queries = []
    for (acc, section), idxs in sorted(groups.items()):
        if len(idxs) < 5 or section == "Front Matter": continue
        c0 = sect[idxs[0]]
        year = (c0["report_date"] or "")[:4]
        q = f"{c0['company'].title()} {c0['form']} {year} {section.split('. ',1)[-1]}"
        gold_s = idxs
        gold_f = [i for i in by_acc_f[acc] if fixed[i]["section"] == section]
        if not gold_f: continue
        s_queries.append({"qid": f"S{len(s_queries)}", "query": q, "accession": acc,
                          "section": section, "gold_section_idx": gold_s, "gold_fixed_idx": gold_f})
    # --- Factoid queries ---
    f_queries = []
    per_acc = defaultdict(int)
    # sentence word position: chunk w0 + word offset of sentence start within chunk text
    candidates = []
    for ci, c in enumerate(sect):
        cum = 0
        for piece in SENT_SPLIT.split(c["text"]):
            s = piece.strip()
            sw = len(s.split())
            start_w = c["w0"] + cum
            if 10 <= sw <= 40:
                figs = FIG.findall(s)
                if len(figs) == 1 and not s.lower().startswith(("see ", "refer to")):
                    candidates.append((c["accession"], start_w, s, ci))
            cum += sw
    rng.shuffle(candidates)
    last_pos = {}
    for acc, wpos, s, ci in candidates:
        if per_acc[acc] >= 12: continue
        if acc in last_pos and abs(wpos - last_pos[acc]) < 400: continue
        c = sect[ci]
        qtext = FIG.sub("", s, count=1)
        qtext = re.sub(r"\s+", " ", qtext).strip()
        year = (c["report_date"] or "")[:4]
        q = f"{c['company'].title()} {c['form']} {year}: {qtext}"
        gold_s = [i for i in by_acc_s[acc] if sect[i]["w0"] <= wpos < sect[i]["w1"]]
        gold_f = [i for i in by_acc_f[acc] if fixed[i]["w0"] <= wpos < fixed[i]["w1"]]
        if not gold_s or not gold_f: continue
        f_queries.append({"qid": f"F{len(f_queries)}", "query": q, "accession": acc,
                          "source_sentence": s, "gold_section_idx": gold_s, "gold_fixed_idx": gold_f})
        per_acc[acc] += 1; last_pos[acc] = wpos
    json.dump({"section_queries": s_queries, "factoid_queries": f_queries},
              open(BASE/"data"/"edgar_queries.json", "w"), indent=1)
    print("section queries", len(s_queries), "factoid queries", len(f_queries))

if __name__ == "__main__":
    main()

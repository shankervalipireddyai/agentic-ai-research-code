#!/usr/bin/env python3
"""Build fixed-window and section-aware chunk corpora from real SEC EDGAR filings.

Text extraction: strip HTML/XBRL tags from the primary filing document, unescape
entities, normalise whitespace. Section detection: EDGAR Item headings
(e.g. 'ITEM 1A. RISK FACTORS') located in the extracted text; a chunk's section
is the last Item heading at or before the chunk start. Both chunkers target
220 words; fixed uses stride 180 (40-word overlap) across the whole document,
section-aware never crosses an Item boundary and uses no overlap.
Outputs gzip'd JSONL with per-chunk word offsets so a factoid sentence found in
one chunking can be located in the other by word position.
"""
import gzip, html, json, pathlib, re, csv
BASE = pathlib.Path(__file__).resolve().parent.parent
TAG = re.compile(r"<[^>]+>")
ITEM = re.compile(r"(?i)\bITEM\s+(1A|1B|1C|7A|9A|9B|9C|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15)\s*[\.\-—:]")
# Standard EDGAR Item titles keyed by item number (10-K naming; for 10-Q Part I/II
# the same number can carry a different title -- documented limitation in the paper).
ITEM_TITLES = {"1":"Business / Financial Statements (by form)","1A":"Risk Factors","1B":"Unresolved Staff Comments",
 "1C":"Cybersecurity","2":"Properties / MD&A (by form)","3":"Legal Proceedings / Quantitative Market Risk (by form)",
 "4":"Mine Safety Disclosures / Controls and Procedures (by form)","5":"Market for Registrant's Common Equity",
 "6":"Reserved / Selected Financial Data","7":"Management's Discussion and Analysis","7A":"Quantitative and Qualitative Disclosures About Market Risk",
 "8":"Financial Statements and Supplementary Data","9":"Changes in and Disagreements with Accountants",
 "9A":"Controls and Procedures","9B":"Other Information","9C":"Disclosure re Foreign Jurisdictions",
 "10":"Directors, Executive Officers and Corporate Governance","11":"Executive Compensation",
 "12":"Security Ownership of Certain Beneficial Owners","13":"Certain Relationships and Related Transactions",
 "14":"Principal Accounting Fees and Services","15":"Exhibits and Financial Statement Schedules"}
TARGET, STRIDE = 220, 180

def extract_text(raw: bytes) -> str:
    t = raw.decode("utf-8", "ignore")
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
    t = TAG.sub(" ", t)
    t = html.unescape(t)
    t = t.replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()

def sections(words):
    """Return list of (start_word_idx, item_label) by scanning joined text with offsets."""
    # Build char offset per word on the fly from the original string instead:
    return None

def find_items(text):
    """Return [(char_start, 'ITEM 1A. RISK FACTORS'), ...] keeping only plausible body headings:
    require the match to be followed (within the heading) by uppercase title; deduplicate by
    keeping first occurrence after previous kept heading + 2000 chars (skips TOC repeats only
    partially -- we keep ALL occurrences and let chunk section = last heading, which matches
    how a reader encounters the document; TOC entries occur before body and are overwritten)."""
    out = []
    for m in ITEM.finditer(text):
        num = m.group(1).upper()
        out.append((m.start(), f"ITEM {num}. {ITEM_TITLES.get(num, '')}"))
    return out

def main():
    prov = list(csv.DictReader(open(BASE/"data"/"provenance"/"edgar_filings.csv")))
    fixed, sect = [], []
    stats = []
    for row in prov:
        text = extract_text((BASE/"data"/"edgar"/row["file"]).read_bytes())
        words = text.split()
        items = find_items(text)
        # word index of each item heading: count words in text[:char_start]
        item_w = [(len(text[:cs].split()), label) for cs, label in items]
        def section_at(widx):
            lab = "Front Matter"
            for wi, l in item_w:
                if wi <= widx: lab = l
                else: break
            return lab
        meta = {"ticker": row["ticker"], "company": row["company"], "form": row["form"],
                "accession": row["accession"], "report_date": row["report_date"]}
        nf = ns = 0
        # fixed-window
        for s in range(0, max(1, len(words)-50), STRIDE):
            chunk = words[s:s+TARGET]
            if len(chunk) < 50: break
            fixed.append({**meta, "chunk_id": f"{row['ticker']}-{row['form']}-F{len(fixed)}",
                          "w0": s, "w1": s+len(chunk), "section": section_at(s),
                          "text": " ".join(chunk)})
            nf += 1
            if s+TARGET >= len(words): break
        # section-aware: segments between successive item word-boundaries
        bounds = [0] + [wi for wi, _ in item_w if 0 < wi < len(words)] + [len(words)]
        bounds = sorted(set(bounds))
        for bi in range(len(bounds)-1):
            seg = words[bounds[bi]:bounds[bi+1]]
            lab = section_at(bounds[bi])
            for s in range(0, len(seg), TARGET):
                chunk = seg[s:s+TARGET]
                if len(chunk) < 50: continue
                sect.append({**meta, "chunk_id": f"{row['ticker']}-{row['form']}-S{len(sect)}",
                             "w0": bounds[bi]+s, "w1": bounds[bi]+s+len(chunk), "section": lab,
                             "text": " ".join(chunk)})
                ns += 1
        stats.append({**meta, "words": len(words), "items_found": len(item_w),
                      "fixed_chunks": nf, "section_chunks": ns})
        print(row["ticker"], row["form"], "words", len(words), "items", len(item_w), "fixed", nf, "sect", ns, flush=True)
    for name, data in [("fixed", fixed), ("section", sect)]:
        with gzip.open(BASE/"data"/f"edgar_chunks_{name}.jsonl.gz", "wt") as f:
            for d in data: f.write(json.dumps(d)+"\n")
    with open(BASE/"data"/"provenance"/"edgar_corpus_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys())); w.writeheader(); w.writerows(stats)
    print("TOTAL fixed", len(fixed), "section", len(sect))

if __name__ == "__main__":
    main()

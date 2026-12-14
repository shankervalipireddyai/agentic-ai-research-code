#!/usr/bin/env python
"""Verify candidate references against the Crossref API and emit
latex/references.bib from returned metadata only. Any candidate that does
not resolve is reported and excluded."""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

CANDIDATES = [
    ("ngai2011datamining", "The application of data mining techniques in financial fraud detection: A classification framework and an academic review of literature"),
    ("abbasi2012metafraud", "Metafraud: A meta-learning framework for detecting financial fraud"),
    ("dalpozzolo2018credit", "Credit card fraud detection: a realistic modeling and a novel learning strategy"),
    ("carcillo2021combining", "Combining unsupervised and supervised learning in credit card fraud detection"),
    ("boltonhand2002", "Statistical fraud detection: A review"),
    ("whitrow2009transaction", "Transaction aggregation as a strategy for credit card fraud detection"),
    ("west2016intelligent", "Intelligent financial fraud detection: A comprehensive review"),
    ("parasuraman1997humans", "Humans and automation: Use, misuse, disuse, abuse"),
    ("leesee2004trust", "Trust in automation: Designing for appropriate reliance"),
    ("endsley2017autonomy", "From here to autonomy: Lessons learned from human-automation research"),
    ("shneiderman2020human", "Human-centered artificial intelligence: Reliable, safe and trustworthy"),
    ("dietvorst2015algorithm", "Algorithm aversion: People erroneously avoid algorithms after seeing them err"),
    ("logg2019algorithm", "Algorithm appreciation: People prefer algorithmic to human judgment"),
    ("stevers2023three", "Three challenges for AI-assisted decision-making"),
    ("rudin2019stop", "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead"),
    ("babic2021beware", "Beware explanations from AI in high stakes decisions"),
    ("tschandl2020human", "Human-computer collaboration for skin cancer recognition"),
    ("mozannar2020consistent", "Consistent estimators for learning to defer to an expert"),
    ("madras2018predict", "Predict responsibly: Improving fairness and accuracy by learning to defer"),
    ("wilder2021learning", "Learning to complement humans"),
    ("bansal2021whole", "Does the whole exceed its parts? The effect of AI explanations on complementary team performance"),
    ("dearteaga2020case", "A case for humans-in-the-loop: Decisions in the presence of erroneous algorithmic scores"),
    ("greenchen2019principles", "The principles and limits of algorithm-in-the-loop decision making"),
    ("bucinca2021trust", "To trust or to think: Cognitive forcing functions can reduce overreliance on AI"),
    ("zhang2020effect", "Effect of confidence and explanation on accuracy and trust calibration in AI-assisted decision making"),
    ("poursabzi2021manipulating", "Manipulating and measuring model interpretability"),
    ("amershi2019guidelines", "Guidelines for human-AI interaction"),
    ("amershi2014power", "Power to the people: The role of humans in interactive machine learning"),
    ("horvitz1999principles", "Principles of mixed-initiative user interfaces"),
    ("klimt2004enron", "The Enron corpus: A new dataset for email classification research"),
    ("cohen2010handoffs", "The published literature on handoffs in hospitals: Deficiencies identified in an extensive review"),
    ("patterson2010patient", "Patient handoffs: Standardized and reliable measurement tools remain elusive"),
    ("kamar2016directions", "Directions in hybrid intelligence: Complementing AI systems with human intelligence"),
    ("vaccaro2019effects", "The effects of mixing machine learning and human judgment"),
]


def query(title):
    url = ("https://api.crossref.org/works?rows=1&query.bibliographic="
           + urllib.parse.quote(title))
    req = urllib.request.Request(url, headers={
        "User-Agent": "paper30-refcheck/1.0 (mailto:shanker.valipireddyai@gmail.com)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.load(r)["message"]["items"]
    return items[0] if items else None


def bib_escape(s):
    return (s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
             .replace("_", r"\_"))


def main():
    out, report = [], []
    for key, title in CANDIDATES:
        try:
            it = query(title)
        except Exception as e:
            report.append(f"{key}: ERROR {e}")
            continue
        if it is None:
            report.append(f"{key}: NOT FOUND")
            continue
        got = (it.get("title") or [""])[0]
        # crude title match check
        norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
        match = norm(got)[:40] == norm(title)[:40] or norm(title)[:25] in norm(got)
        authors = " and ".join(
            f"{a.get('family','')}, {a.get('given','')}".strip(", ")
            for a in it.get("author", []))
        year = None
        for k in ("issued", "published-print", "published-online"):
            if it.get(k, {}).get("date-parts"):
                year = it[k]["date-parts"][0][0]
                break
        venue = (it.get("container-title") or [""])[0]
        entry = [f"@{ 'article' if venue else 'inproceedings' }{{{key},",
                 f"  author = {{{bib_escape(authors)}}},",
                 f"  title = {{{bib_escape(got)}}},"]
        if venue:
            entry.append(f"  journal = {{{bib_escape(venue)}}},"
                         if it.get("type") == "journal-article"
                         else f"  booktitle = {{{bib_escape(venue)}}},")
        if year:
            entry.append(f"  year = {{{year}}},")
        if it.get("volume"):
            entry.append(f"  volume = {{{it['volume']}}},")
        if it.get("page"):
            entry.append(f"  pages = {{{it['page'].replace('-', '--')}}},")
        if it.get("DOI"):
            entry.append(f"  doi = {{{it['DOI']}}},")
        entry.append("}")
        out.append("\n".join(entry))
        report.append(f"{key}: {'OK' if match else 'CHECK'} -> {got} | "
                      f"{venue} | {year} | doi={it.get('DOI')}")
        time.sleep(0.3)
    (BASE / "latex").mkdir(exist_ok=True)
    (BASE / "latex" / "references.bib").write_text("\n\n".join(out) + "\n")
    (BASE / "results" / "ref_verification.txt").write_text("\n".join(report))
    print("\n".join(report))
    print(f"\n{len(out)} entries written")


if __name__ == "__main__":
    main()

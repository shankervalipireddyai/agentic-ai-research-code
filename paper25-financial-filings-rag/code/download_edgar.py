#!/usr/bin/env python3
"""Download real SEC EDGAR 10-K / 10-Q filings for a documented company set.
Source: https://www.sec.gov/cgi-bin/browse-edgar (data.sec.gov submissions API)
User-Agent declared per SEC fair-access policy. No employer data; public filings only.
"""
import json, re, time, urllib.request, pathlib, csv, sys
BASE = pathlib.Path(__file__).resolve().parent.parent
OUT = BASE/"data"/"edgar"; OUT.mkdir(parents=True, exist_ok=True)
PROV = BASE/"data"/"provenance"; PROV.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Shanker Valipireddy research shanker.valipireddyai@gmail.com"}
UA2 = {"User-Agent": "Shanker Valipireddy research shanker.valipireddyai@gmail.com"}
# ticker -> CIK (from SEC company_tickers.json, verified at download time below)
WANT = ["JPM","BAC","WFC","C","GS","MS","AAPL","MSFT","AMZN","GOOGL","META","NVDA","XOM","CVX","JNJ","PG","HD","UNH","MA","V","WMT","PFE","KO","PEP","CSCO","ORCL","IBM","INTC","VZ","TSLA","NFLX","ADBE","CRM","COST","ABBV","MRK","LLY","AVGO","TXN","QCOM","HON"]
def get(url, ua, binary=False):
    req = urllib.request.Request(url, headers=ua)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    return data if binary else data.decode("utf-8", "ignore")
tickers = json.loads(get("https://www.sec.gov/files/company_tickers.json", UA2))
by_ticker = {v["ticker"]: v for v in tickers.values()}
rows=[]
for t in WANT:
    info = by_ticker.get(t)
    if not info: print("missing ticker", t); continue
    cik = str(info["cik_str"]).zfill(10)
    try:
        sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik}.json", UA))
    except Exception as e:
        print("sub fail", t, e); continue
    recent = sub["filings"]["recent"]
    picked=[]
    for form_want in ["10-K","10-Q"]:
        n=0
        for i, form in enumerate(recent["form"]):
            if form==form_want and recent["primaryDocument"][i]:
                picked.append(i); n+=1
                if n>=3: break
    for i in picked:
        acc = recent["accessionNumber"][i]; acc_nodash = acc.replace("-","")
        doc = recent["primaryDocument"][i]
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{doc}"
        fn = OUT/f"{t}_{recent['form'][i]}_{acc_nodash}.htm"
        if not fn.exists():
            try:
                data = get(url, UA2, binary=True)
                fn.write_bytes(data)
            except Exception as e:
                print("dl fail", t, url, e); continue
            time.sleep(0.15)
        rows.append({"ticker":t,"company":info["title"],"cik":cik,"form":recent["form"][i],
                     "accession":acc,"filing_date":recent["filingDate"][i],"report_date":recent["reportDate"][i],
                     "primary_document":doc,"url":url,"bytes":fn.stat().st_size,"file":fn.name})
        print(t, recent["form"][i], acc, fn.stat().st_size)
with open(PROV/"edgar_filings.csv","w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("TOTAL filings", len(rows))

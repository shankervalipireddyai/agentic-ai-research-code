"""Collect REAL schemas from Socrata catalog + views API for NYC and Chicago.
Parallel fetch, resumable: raw views JSON saved per dataset; CSV rebuilt from raw files.
No synthetic data."""
import json, urllib.request, urllib.parse, csv, os
from concurrent.futures import ThreadPoolExecutor
BASE = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(BASE, "data", "socrata_raw"); os.makedirs(RAW, exist_ok=True)
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent":"Paper28-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r: return json.load(r)
def fetch(args):
    domain, did = args
    path = os.path.join(RAW, f"{domain}_{did}.json")
    if os.path.exists(path): return did
    try:
        v = get(f"https://{domain}/api/views/{did}")
        with open(path, "w") as f: json.dump(v, f)
    except Exception as e: print("fail", did, e, flush=True)
    return did
jobs = []
for domain in ["data.cityofnewyork.us", "data.cityofchicago.org"]:
    offset = 0; ids = []
    while len(ids) < 400:
        q = urllib.parse.urlencode({"domains": domain, "only": "datasets", "limit": 100, "offset": offset})
        d = get(f"https://api.us.socrata.com/api/catalog/v1?{q}")
        res = d.get("results", [])
        if not res: break
        ids += [r["resource"]["id"] for r in res]; offset += 100
        if len(res) < 100: break
    jobs += [(domain, i) for i in ids[:350]]
    print(domain, len(ids[:350]), flush=True)
with ThreadPoolExecutor(max_workers=12) as ex:
    list(ex.map(fetch, jobs))
rows = []
for fn in sorted(os.listdir(RAW)):
    if not fn.endswith(".json"): continue
    domain, did = fn[:-5].rsplit("_", 1)
    v = json.load(open(os.path.join(RAW, fn)))
    cols = v.get("columns", [])
    rows.append({"domain": domain, "dataset_id": did, "name": v.get("name", ""),
        "created_at": v.get("createdAt", ""), "updated_at": v.get("viewLastModified", ""),
        "n_columns": len(cols),
        "columns_json": json.dumps([{"name": c.get("fieldName", ""), "display": c.get("name", ""), "type": c.get("dataTypeName", "")} for c in cols])})
with open(os.path.join(BASE, "results", "socrata_schemas.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("TOTAL", len(rows))

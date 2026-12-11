#!/usr/bin/env python
"""Paper 21, step 1: parse REAL LogHub logs (HDFS, BGL, HealthApp).

Template extraction: deterministic normalisation (Drain-style): block ids,
IPs, numbers, hex strings and file paths are replaced by <*>, the remaining
constant text is the event template. No synthetic data anywhere: every row
below comes from the downloaded LogHub files (see data/PROVENANCE.md).

Outputs (results/):
  hdfs_block_features.csv   one row per HDFS block (label from LogHub)
  hdfs_drift_chunks.csv     20 chronological chunks: drift/observability stats
  bgl_hourly_windows.csv    one row per clock hour (label = alert present)
  bgl_daily_drift.csv       per-day drift stats for BGL
  healthapp_daily.csv       per-day volume/template stats for HealthApp
  parse_stats.json          line counts, template counts, coverage stats
"""
import csv, json, math, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA, RES = BASE / "data", BASE / "results"
RES.mkdir(exist_ok=True)

RE_IP = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?")
RE_BLK = re.compile(r"blk_-?\d+")
RE_HEX = re.compile(r"\b[0-9a-fA-F]{8,}\b")
RE_PATH = re.compile(r"/[\w\-./]+")
RE_NUM = re.compile(r"\b\d+\b")
RE_WS = re.compile(r"\s+")

def template_of(msg: str) -> str:
    t = RE_BLK.sub("<*>", msg)
    t = RE_IP.sub("<*>", t)
    t = RE_PATH.sub("<*>", t)
    t = RE_HEX.sub("<*>", t)
    t = RE_NUM.sub("<*>", t)
    return RE_WS.sub(" ", t).strip()

ERROR_HINT = ("exception", "error", "fail", "warn", "denied", "timeout", "invalid")

def entropy(counts):
    tot = sum(counts)
    if tot == 0: return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts if c > 0)

# ---------------------------------------------------------------- HDFS
def parse_hdfs():
    t0 = time.time()
    log = DATA / "hdfs_v1" / "HDFS.log"
    labels = {}
    with open(DATA / "hdfs_v1" / "preprocessed" / "anomaly_label.csv") as f:
        for row in csv.DictReader(f):
            labels[row["BlockId"]] = 1 if row["Label"] == "Anomaly" else 0
    official = []
    with open(DATA / "hdfs_v1" / "preprocessed" / "HDFS.log_templates.csv") as f:
        for row in csv.DictReader(f):
            official.append(row["EventTemplate"])
    official_norm = {template_of(t.replace("[*]", " <*> ")) for t in official}

    blocks = {}            # blk -> Counter(template)
    block_order = []       # first-appearance order
    tmpl_counter = Counter()
    n_lines = 0
    n_with_block = 0
    CH = 20
    chunk_bounds = None    # filled after first pass count known? use streaming chunks by line index / total
    total_lines = 11175629  # wc -l, verified in PROVENANCE.md
    chunk_size = total_lines // CH + 1
    chunks = [dict(lines=0, tmpl=Counter(), err=0) for _ in range(CH)]
    ref_vocab = set()      # templates seen in chunk 0 (reference period)
    unseen_per_chunk = [0] * CH

    with open(log, errors="replace") as f:
        for i, line in enumerate(f):
            n_lines += 1
            ch = min(i // chunk_size, CH - 1)
            # content after "component:" ; header: date time pid level comp: msg
            parts = line.rstrip("\n").split(" ", 5)
            msg = parts[5] if len(parts) > 5 else line
            if ": " in msg:
                msg = msg.split(": ", 1)[1]
            tpl = template_of(msg)
            tmpl_counter[tpl] += 1
            c = chunks[ch]
            c["lines"] += 1
            c["tmpl"][tpl] += 1
            low = tpl.lower()
            if any(h in low for h in ERROR_HINT):
                c["err"] += 1
            if ch == 0:
                ref_vocab.add(tpl)
            elif tpl not in ref_vocab:
                unseen_per_chunk[ch] += 1
            m = RE_BLK.search(line)
            if m:
                n_with_block += 1
                blk = m.group(0)
                bc = blocks.get(blk)
                if bc is None:
                    bc = blocks[blk] = Counter()
                    block_order.append(blk)
                bc[tpl] += 1
    vocab = sorted(tmpl_counter)
    vidx = {t: j for j, t in enumerate(vocab)}
    corpus_share = {t: tmpl_counter[t] / n_lines for t in vocab}

    # per-block feature rows
    rows = []
    for order, blk in enumerate(block_order):
        bc = blocks[blk]
        n = sum(bc.values())
        counts = [bc.get(t, 0) for t in vocab]
        err = sum(bc[t] for t in bc if any(h in t.lower() for h in ERROR_HINT))
        unseen = sum(bc[t] for t in bc if t not in ref_vocab)
        rows.append(dict(
            block=blk, order=order, label=labels.get(blk, -1), n_events=n,
            distinct_templates=len(bc), distinct_ratio=len(bc) / n,
            template_entropy=entropy(counts),
            error_frac=err / n, unseen_frac=unseen / n,
            min_template_share=min(corpus_share[t] for t in bc),
            counts=counts))
    labelled = [r for r in rows if r["label"] >= 0]
    with open(RES / "hdfs_block_features.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "order", "label", "n_events", "distinct_templates",
                    "distinct_ratio", "template_entropy", "error_frac",
                    "unseen_frac", "log_min_template_share"] +
                   [f"cnt_{j}" for j in range(len(vocab))])
        for r in labelled:
            w.writerow([r["block"], r["order"], r["label"], r["n_events"],
                        r["distinct_templates"], round(r["distinct_ratio"], 6),
                        round(r["template_entropy"], 6), round(r["error_frac"], 6),
                        round(r["unseen_frac"], 6),
                        round(math.log10(max(r["min_template_share"], 1e-12)), 4)] +
                       r["counts"])
    # drift chunks: JS divergence vs chunk 0 + unseen rate
    def js_div(p, q):
        keys = set(p) | set(q)
        s = 0.0
        for k in keys:
            pk, qk = p.get(k, 0.0), q.get(k, 0.0)
            mk = 0.5 * (pk + qk)
            if pk > 0: s += 0.5 * pk * math.log2(pk / mk)
            if qk > 0: s += 0.5 * qk * math.log2(qk / mk)
        return s
    ref_dist = {t: c / chunks[0]["lines"] for t, c in chunks[0]["tmpl"].items()}
    with open(RES / "hdfs_drift_chunks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk", "lines", "distinct_templates", "unseen_rate",
                    "js_divergence_vs_ref", "error_template_frac"])
        for ch, c in enumerate(chunks):
            dist = {t: n / c["lines"] for t, n in c["tmpl"].items()}
            w.writerow([ch, c["lines"], len(c["tmpl"]),
                        round(unseen_per_chunk[ch] / max(c["lines"], 1), 6),
                        round(js_div(dist, ref_dist), 6),
                        round(c["err"] / max(c["lines"], 1), 6)])
    stats = dict(
        hdfs_lines=n_lines, hdfs_lines_with_block=n_with_block,
        hdfs_blocks=len(block_order), hdfs_blocks_labelled=len(labelled),
        hdfs_templates_extracted=len(vocab),
        hdfs_official_templates=len(official),
        hdfs_extracted_matching_official=len([t for t in vocab if t in official_norm]),
        hdfs_ref_vocab_size=len(ref_vocab),
        hdfs_parse_seconds=round(time.time() - t0, 1))
    print("HDFS:", stats, flush=True)
    return stats

# ---------------------------------------------------------------- BGL
def parse_bgl():
    t0 = time.time()
    log = DATA / "bgl" / "BGL.log"
    hourly = {}   # hour_index -> dict
    daily = {}
    tmpl_counter = Counter()
    n_lines = 0
    first_ts = None
    with open(log, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 9)
            if len(parts) < 10:
                continue
            flag, ts = parts[0], int(parts[1])
            msg = parts[9]
            if first_ts is None: first_ts = ts
            n_lines += 1
            tpl = template_of(msg)
            tmpl_counter[tpl] += 1
            hour = (ts - first_ts) // 3600
            day = (ts - first_ts) // 86400
            h = hourly.setdefault(hour, dict(lines=0, alerts=0, tmpl=Counter()))
            h["lines"] += 1; h["tmpl"][tpl] += 1
            if flag != "-": h["alerts"] += 1
            d = daily.setdefault(day, dict(lines=0, alerts=0, tmpl=Counter()))
            d["lines"] += 1; d["tmpl"][tpl] += 1
            if flag != "-": d["alerts"] += 1
    vocab = [t for t, c in tmpl_counter.most_common(200)]
    ref_vocab = set()
    for day in sorted(daily)[:7]:
        ref_vocab |= set(daily[day]["tmpl"])
    with open(RES / "bgl_hourly_windows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hour", "lines", "alerts", "has_alert", "distinct_templates",
                    "template_entropy", "unseen_frac"] +
                   [f"frac_{j}" for j in range(len(vocab))])
        for hour in sorted(hourly):
            h = hourly[hour]
            counts = [h["tmpl"].get(t, 0) for t in vocab]
            unseen = sum(c for t, c in h["tmpl"].items() if t not in ref_vocab)
            w.writerow([hour, h["lines"], h["alerts"], int(h["alerts"] > 0),
                        len(h["tmpl"]), round(entropy(list(h["tmpl"].values())), 6),
                        round(unseen / h["lines"], 6)] +
                       [round(c / h["lines"], 6) for c in counts])
    with open(RES / "bgl_daily_drift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "lines", "alerts", "alert_rate", "distinct_templates", "unseen_frac"])
        for day in sorted(daily):
            d = daily[day]
            unseen = sum(c for t, c in d["tmpl"].items() if t not in ref_vocab)
            w.writerow([day, d["lines"], d["alerts"], round(d["alerts"] / d["lines"], 6),
                        len(d["tmpl"]), round(unseen / d["lines"], 6)])
    stats = dict(bgl_lines=n_lines, bgl_hours=len(hourly), bgl_days=len(daily),
                 bgl_templates_extracted=len(tmpl_counter),
                 bgl_ref_vocab_size=len(ref_vocab),
                 bgl_parse_seconds=round(time.time() - t0, 1))
    print("BGL:", stats, flush=True)
    return stats

# ---------------------------------------------------------------- HealthApp
def parse_healthapp():
    t0 = time.time()
    log = DATA / "healthapp" / "HealthApp.log"
    daily = {}
    tmpl_counter = Counter()
    n_lines = 0
    n_bad_ts = 0
    RE_DAY = re.compile(r"^(\d{8})-")
    with open(log, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("|", 3)
            if len(parts) < 4: continue
            m = RE_DAY.match(parts[0])
            tpl = template_of(parts[3])
            if not m:
                # 57,915 HealthApp lines carry a truncated timestamp
                # (e.g. "201811-0:0:0:190"); counted, excluded from daily rows
                n_bad_ts += 1
                tmpl_counter[tpl] += 1
                n_lines += 1
                continue
            day = m.group(1)
            tmpl_counter[tpl] += 1
            n_lines += 1
            d = daily.setdefault(day, dict(lines=0, tmpl=Counter(), comps=Counter()))
            d["lines"] += 1; d["tmpl"][tpl] += 1; d["comps"][parts[1]] += 1
    days = sorted(daily)
    ref_vocab = set()
    for day in days[:7]:
        ref_vocab |= set(daily[day]["tmpl"])
    with open(RES / "healthapp_daily.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "lines", "distinct_templates", "distinct_components", "unseen_frac"])
        for day in days:
            d = daily[day]
            unseen = sum(c for t, c in d["tmpl"].items() if t not in ref_vocab)
            w.writerow([day, d["lines"], len(d["tmpl"]), len(d["comps"]),
                        round(unseen / d["lines"], 6)])
    stats = dict(healthapp_lines=n_lines, healthapp_days=len(days),
                 healthapp_malformed_timestamp_lines=n_bad_ts,
                 healthapp_templates_extracted=len(tmpl_counter),
                 healthapp_parse_seconds=round(time.time() - t0, 1))
    print("HealthApp:", stats, flush=True)
    return stats

if __name__ == "__main__":
    stats = {}
    stats.update(parse_hdfs())
    stats.update(parse_bgl())
    stats.update(parse_healthapp())
    stats["total_lines"] = stats["hdfs_lines"] + stats["bgl_lines"] + stats["healthapp_lines"]
    with open(RES / "parse_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("TOTAL:", stats["total_lines"])

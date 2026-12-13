"""Collect REAL Airflow example-DAG evolution via the GitHub REST API (JSON only;
no clone is executed). Commits touching the example_dags paths in apache/airflow,
plus file-level change records for an evenly spaced sample of commits
(unauthenticated API rate limit documented in BUILD_NOTES)."""
import json, os, csv, urllib.request, urllib.parse, time
BASE = os.path.join(os.path.dirname(__file__), "..")
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Paper28-research", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r: return json.load(r), r.headers
commits = []
for path in ["airflow-core/src/airflow/example_dags", "airflow/example_dags"]:
    page = 1
    while page <= 3:
        q = urllib.parse.urlencode({"path": path, "per_page": 100, "page": page})
        d, _ = get(f"https://api.github.com/repos/apache/airflow/commits?{q}")
        if not d: break
        for c in d:
            commits.append({"sha": c["sha"], "date": c["commit"]["author"]["date"],
                            "subject": c["commit"]["message"].split("\n")[0][:120], "path_scope": path})
        if len(d) < 100: break
        page += 1
seen = {}
for c in commits: seen[c["sha"]] = c
commits = sorted(seen.values(), key=lambda x: x["date"])
print("commits touching example_dags:", len(commits), flush=True)
# evenly spaced sample of 40 commits for file-level detail
idx = sorted(set(int(i * (len(commits) - 1) / 39) for i in range(40))) if len(commits) > 40 else range(len(commits))
rows = []
for i in idx:
    c = commits[i]
    try:
        d, _ = get(f"https://api.github.com/repos/apache/airflow/commits/{c['sha']}")
    except Exception as e:
        print("detail fail", c["sha"], e, flush=True); continue
    for f in d.get("files", []):
        if "example_dags" in f["filename"]:
            rows.append({"sha": c["sha"], "date": c["date"], "subject": c["subject"],
                         "status": f["status"], "path": f["filename"],
                         "additions": f.get("additions", 0), "deletions": f.get("deletions", 0)})
    time.sleep(0.2)
with open(os.path.join(BASE, "results", "airflow_commits.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sha", "date", "subject", "path_scope"]); w.writeheader(); w.writerows(commits)
with open(os.path.join(BASE, "results", "airflow_dag_changes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["sha", "date", "subject", "status", "path", "additions", "deletions"]); w.writeheader(); w.writerows(rows)
summary = {"repo": "https://github.com/apache/airflow", "commits_touching_example_dags": len(commits),
  "first_date": commits[0]["date"] if commits else None, "last_date": commits[-1]["date"] if commits else None,
  "sampled_commits_for_file_detail": len(idx), "file_change_records": len(rows),
  "distinct_files_in_sample": len(set(r["path"] for r in rows)),
  "status_counts_sample": {s: sum(1 for r in rows if r["status"] == s) for s in sorted(set(r["status"] for r in rows))}}
json.dump(summary, open(os.path.join(BASE, "results", "airflow_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))

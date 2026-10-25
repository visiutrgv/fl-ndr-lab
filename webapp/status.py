"""Generate status.json for the public progress dashboard.

    python3 webapp/status.py --runs runs --out webapp/status.json

Reads the run folders and writes a compact JSON summary: which of the six
deployments are done, running, or pending, how far a running one has progressed,
and the graded results for finished ones. Standard library only, so it runs
without the analysis virtualenv.

It deliberately emits no IP addresses, host names, file paths, or other infra
detail. Only experiment progress and metrics, safe to serve publicly.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

# The planned six deployments, in run order.
DEPLOYMENTS = [
    ("full-s1", "full", "s1"), ("full-s2", "full", "s2"), ("full-s3", "full", "s3"),
    ("late-s1", "late", "s1"), ("late-s2", "late", "s2"), ("late-s3", "late", "s3"),
]
ORGS = ["org-a", "org-b", "org-c"]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def _sessions(dep_dir: Path) -> tuple[int, int]:
    """(sessions recorded, sessions planned) summed across this deployment's hosts."""
    done = total = 0
    for org in ORGS:
        for host_dir in sorted((dep_dir / org).glob("*/")):
            man = host_dir / "manifest.jsonl"
            if man.exists():
                done += sum(1 for _ in man.open())
            plan = host_dir / "plan.yaml"
            if plan.exists():
                # Count "session_id:" lines without a YAML parser
                total += sum(1 for line in plan.open() if "session_id:" in line)
    return done, total


def _results(dep_dir: Path) -> list[dict]:
    csv_path = dep_dir / "report" / "results.csv"
    if not csv_path.exists():
        return []
    rows = []
    with csv_path.open() as fh:
        for r in csv.DictReader(fh):
            def num(key, nd=2):
                try:
                    return round(float(r[key]), nd)
                except (KeyError, ValueError, TypeError):
                    return None
            rows.append({
                "org": r.get("org_id"),
                "method": r.get("method"),
                "recall": num("episode_recall"),
                "fa_per_day": num("false_alerts_per_host_day", 1),
                "cand": num("candidate_recall"),
                "episodes": int(float(r["episodes"])) if r.get("episodes") else None,
            })
    return rows


def build(runs: Path) -> dict:
    deployments = []
    counts = {"done": 0, "running": 0, "pending": 0}
    for dep_id, variant, seed in DEPLOYMENTS:
        d = runs / dep_id
        report = d / "report.txt"
        done_sessions, total_sessions = _sessions(d) if d.exists() else (0, 0)

        if report.exists():
            state = "done"
            progress = 1.0
            finished_at = _iso(report.stat().st_mtime)
        elif d.exists() and done_sessions > 0:
            state = "running"
            progress = round(done_sessions / total_sessions, 3) if total_sessions else None
            finished_at = None
        else:
            state = "pending"
            progress = 0.0
            finished_at = None
        counts[state] += 1

        started_at = None
        log = d / "run.log"
        if log.exists():
            started_at = _iso(log.stat().st_mtime if state != "running" else d.stat().st_ctime)

        deployments.append({
            "id": dep_id, "variant": variant, "seed": seed, "state": state,
            "progress": progress, "sessions_done": done_sessions,
            "sessions_total": total_sessions or None,
            "started_at": started_at, "finished_at": finished_at,
            "results": _results(d) if state == "done" else [],
        })

    return {
        "title": "FL-NDR: Benign-Behavior Transfer",
        "subtitle": "Live research progress",
        "generated_at": _iso(time.time()),
        "overall": {**counts, "total": len(DEPLOYMENTS)},
        "note": "Preliminary. Results are a single deployment seed each; the study "
                "pools three seeds. Numbers will change.",
        "deployments": deployments,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("webapp/status.json"))
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(build(a.runs), indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

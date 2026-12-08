#!/usr/bin/env python3
"""Keep only the final attempt's records in each host manifest of one deployment.

Why: full-s2 was started three times into the same folder (19:01, 19:15 and
20:17 UTC on 2026-10-25). The scenario runner appends to manifest.jsonl, so the
two interrupted attempts left extra records with the same session ids, and
flndr.research refuses the manifest. The 20:17 attempt is the one that ran the
full schedule; its start is run_start_ts in each host's run.json, and the analysis
already measures every phase from that time.

Rule: a record is kept only if start_ts >= run_start_ts for its host. Nothing
else is changed. The tool refuses to write if, after filtering, a session id is
still duplicated or a planned session has no record.

    python3 lab/research/repair-manifest.py runs/full-s2            # dry run
    python3 lab/research/repair-manifest.py runs/full-s2 --apply    # write

--apply renames each original to manifest.jsonl.pre-repair (kept as evidence)
and writes the filtered manifest in its place. Run it as the user that owns the
host folders; the manifest files themselves may be owned by root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

try:
    import yaml
except ImportError:  # plan check is skipped without PyYAML
    yaml = None


def repair_host(host_dir: Path, apply: bool) -> bool:
    manifest = host_dir / "manifest.jsonl"
    backup = host_dir / "manifest.jsonl.pre-repair"
    start = float(json.loads((host_dir / "run.json").read_text())["run_start_ts"])

    lines = [l for l in manifest.read_text().splitlines() if l.strip()]
    recs = [json.loads(l) for l in lines]
    keep = [l for l, r in zip(lines, recs) if float(r["start_ts"]) >= start]
    kept_ids = Counter(json.loads(l)["session_id"] for l in keep)

    dups = [s for s, n in kept_ids.items() if n > 1]
    missing = []
    if yaml is not None and (host_dir / "plan.yaml").exists():
        plan = yaml.safe_load((host_dir / "plan.yaml").read_text())
        missing = [s["session_id"] for s in plan["sessions"] if s["session_id"] not in kept_ids]

    ok = not dups and not missing
    print(f"{host_dir}: {len(lines)} records -> {len(keep)} kept, "
          f"{len(lines) - len(keep)} dropped (start before {start:.3f}), "
          f"duplicates after: {len(dups)}, planned sessions missing: {len(missing)}"
          + ("" if ok else "  << NOT OK"))
    if not ok or not apply:
        return ok

    if backup.exists():
        print(f"  {backup} already exists; leaving this host as is", file=sys.stderr)
        return False
    tmp = host_dir / "manifest.jsonl.repair-tmp"
    tmp.write_text("\n".join(keep) + "\n")
    os.replace(manifest, backup)   # rename needs write on the folder, not the file
    os.replace(tmp, manifest)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--apply", action="store_true", help="write the filtered manifests")
    a = ap.parse_args(argv)

    hosts = sorted(p.parent for p in a.run_dir.glob("org-*/*/manifest.jsonl"))
    if not hosts:
        print(f"no host manifests under {a.run_dir}", file=sys.stderr)
        return 1
    if yaml is None:
        print("warning: PyYAML missing, planned session check skipped", file=sys.stderr)
    results = [repair_host(h, a.apply) for h in hosts]
    if not all(results):
        print("\nNot all hosts are clean; nothing was written for those hosts.", file=sys.stderr)
        return 1
    print("\nAll hosts clean." + ("" if a.apply else " Dry run only: add --apply to write."))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Peer observed transfer test (protocol H1, H2, H3): target late, peers full.

    python -m flndr.transfer runs --seeds s1 --config configs/research.yaml

For each deployment seed and each target organization, federate:

- the target org from ``runs/late-<seed>``  (backup appears only in its test phase)
- the two peer orgs from ``runs/full-<seed>`` (backup present in their training)

This is the protocol's "peer observed" condition: the service is absent from the
target's train and validation and present in the peers' training. Every org is
measured from its own run start, so orgs from different deployments of the same
seed share one phase plan. Nothing is re-captured; this re-reads the verified
manifests and Zeek logs and runs the same ``flndr.experiment.run`` as every report.

Writes ``runs/transfer-<target>-<seed>/report/``:

- ``results.csv``  same columns as flndr.research (all three orgs; the target row
                   is the one H1 and H2 grade)
- ``per_case.csv`` target org only: test episodes and detections per attack case
                   and method (H3)

Check built into the output: the target's ``local`` row must equal the same org's
local row in ``runs/late-<seed>/report/results.csv``, because local training never
sees the peers and every seed is fixed. The script prints that comparison and
exits non zero if it fails, so a wiring mistake cannot pass silently.

Test is opened once per combination: treat the first run as the frozen result.

``--model-seed N`` repeats the combination with classifier seed N (protocol: three
model seeds) and writes ``report-m<N>/``; run ``flndr.research --model-seed N`` on
the late deployment first, since the local check compares against it.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd

from .experiment import run
from .research import load_config, load_org, report_dirname, with_model_seed

ORGS = ["org-a", "org-b", "org-c"]
CASES = ["distinct", "overlapping", "matched"]
CHECK_COLS = ["episodes", "episodes_detected", "false_alerts", "host_days"]


def _as_list(cell) -> list[str]:
    if isinstance(cell, (list, tuple)):
        return list(cell)
    s = str(cell).strip()
    return [] if s in ("", "[]", "nan") else list(ast.literal_eval(s))


def per_case(res: pd.DataFrame, target: str, case_of: dict[str, str]) -> pd.DataFrame:
    rows = []
    for _, r in res[res["org_id"] == target].iterrows():
        test_eps = _as_list(r["test_episodes"])
        missed = set(_as_list(r["undetected_episodes"]))
        for case in CASES:
            eps = [e for e in test_eps if case_of.get(e) == case]
            rows.append({"method": r["method"], "org_id": target, "attack_case": case,
                         "episodes": len(eps), "detected": len(eps) - len(missed.intersection(eps))})
        unknown = [e for e in test_eps if e not in case_of]
        if unknown:
            raise ValueError(f"{target}: {len(unknown)} test episodes with no attack_case, e.g. {unknown[:3]}")
    return pd.DataFrame(rows)


def check_local(res: pd.DataFrame, target: str, late_csv: Path) -> tuple[bool, str]:
    if not late_csv.exists():
        return True, f"(no {late_csv} to compare against; check skipped)"
    late = pd.read_csv(late_csv)
    a = res[(res["org_id"] == target) & (res["method"] == "local")][CHECK_COLS].reset_index(drop=True)
    b = late[(late["org_id"] == target) & (late["method"] == "local")][CHECK_COLS].reset_index(drop=True)
    same = len(a) == len(b) == 1 and all(
        abs(float(a.at[0, c]) - float(b.at[0, c])) < 1e-9 for c in CHECK_COLS)
    msg = ("local row matches " if same else "LOCAL ROW DIFFERS from ") + str(late_csv)
    if not same:
        msg += f"\n  transfer: {a.to_dict('records')}\n  late:     {b.to_dict('records')}"
    return same, msg


def run_one(runs: Path, seed: str, target: str, config: Path,
            model_seed: int | None = None) -> tuple[pd.DataFrame, bool]:
    late_dir, full_dir = runs / f"late-{seed}", runs / f"full-{seed}"
    for d in (late_dir, full_dir):
        if not d.exists():
            raise FileNotFoundError(f"{d} missing; this combination needs both deployments")
    cfg = with_model_seed(load_config(config), model_seed)
    orgs = [load_org(late_dir if o == target else full_dir, o) for o in ORGS]
    res = run(orgs, cfg)

    tgt = next(o for o in orgs if o.org_id == target)
    case_of = {r.episode_id: r.attack_case for r in tgt.records
               if r.intended_label == "malicious" and r.episode_id}

    out = runs / f"transfer-{target.replace('org-', '')}-{seed}" / report_dirname(model_seed)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "results.csv", index=False)
    pc = per_case(res, target, case_of)
    pc.to_csv(out / "per_case.csv", index=False)

    ok, msg = check_local(res, target, late_dir / report_dirname(model_seed) / "results.csv")
    cols = ["method", "org_id", "threshold_feasible", "episodes", "episode_recall",
            "candidate_recall", "false_alerts", "false_alerts_per_host_day"]
    ms = "" if model_seed is None else f", model seed {model_seed}"
    print(f"\n=== target {target}, seed {seed}{ms}: {target} from late-{seed}, peers from full-{seed} ===")
    print(res[res["org_id"] == target][cols].to_string(index=False))
    print(pc.pivot_table(index="attack_case", columns="method", values=["detected", "episodes"]).to_string())
    print(msg)
    print(f"written to {out}")
    return res, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flndr.transfer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--seeds", nargs="+", default=["s1"])
    ap.add_argument("--targets", nargs="+", default=ORGS)
    ap.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    ap.add_argument("--model-seed", type=int, default=None,
                    help="classifier seed; writes report-m<N>/ and checks against late-<seed>/report-m<N>/")
    a = ap.parse_args(argv)

    all_ok = True
    for seed in a.seeds:
        for target in a.targets:
            _, ok = run_one(a.runs_dir, seed, target, a.config, a.model_seed)
            all_ok &= ok
    if not all_ok:
        print("\nAt least one local check failed: do not use these results.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

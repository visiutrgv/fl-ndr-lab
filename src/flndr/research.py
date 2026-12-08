"""Multi organization research report for one deployment (one variant and seed).

    python -m flndr.research runs/full-s1 --config configs/research.yaml

Run folder layout (written by lab/research/run-research.sh, Zeek run per org):

    runs/<id>/<org>/<host>/manifest.jsonl, run.json
    runs/<id>/<org>/storage/            shared server receipt
    runs/<id>/<org>/zeek/conn.log       Zeek over that org's capture

For each org, all three hosts' manifests are combined and graded against that org's
single conn.log. Runs local, FedAvg and FedRep together and writes one results table
plus per org ledgers. Thresholds come from validation; test is graded once.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from .experiment import ExperimentConfig, OrgInput, run
from .detector import DetectorConfig
from .features import FeatureConfig
from .fed.reference import FedConfig
from .manifest import load_manifest
from .splits import PhasePlan
from .verify import VerifyConfig
from .zeek import read_json_log


def load_config(path: Path) -> ExperimentConfig:
    c = yaml.safe_load(path.read_text())
    return ExperimentConfig(
        phases=PhasePlan({k: tuple(v) for k, v in c["phases"].items()}, c.get("embargo_s", 0)),
        features=FeatureConfig(window_s=c["window_s"]),
        detector=DetectorConfig(**c.get("detector", {})),
        verify=VerifyConfig(**c.get("verify", {})),
        fed=FedConfig(**c.get("fed", {})),
        benign_sample_rate=c.get("benign_sample_rate", 0.2),
        recall_target=c["recall_target"],
        zeek_logging_delay_s=c.get("zeek_logging_delay_s", 0.0),
        methods=tuple(c.get("methods", ["local", "fedavg", "fedrep"])),
        model=c.get("model", "numpy"),
        hidden=tuple(c.get("hidden", [64, 32])),
    )


def with_model_seed(cfg: ExperimentConfig, model_seed: int | None) -> ExperimentConfig:
    """Protocol model seeds vary only the classifier seed (initialization and batch
    order). The detector seed, which also picks the sampled benign training rows, is
    left as configured, so every model seed trains on the same rows."""
    if model_seed is None:
        return cfg
    return dataclasses.replace(cfg, fed=dataclasses.replace(cfg.fed, seed=model_seed))


def report_dirname(model_seed: int | None) -> str:
    return "report" if model_seed is None else f"report-m{model_seed}"


def load_org(run_dir: Path, org: str) -> OrgInput:
    org_dir = run_dir / org
    records, starts, duration = [], [], None
    for host_dir in sorted(p for p in org_dir.iterdir() if (p / "manifest.jsonl").exists()):
        records += load_manifest(host_dir / "manifest.jsonl")
        meta = json.loads((host_dir / "run.json").read_text())
        starts.append(meta["run_start_ts"])
        plan = yaml.safe_load((host_dir / "plan.yaml").read_text())
        duration = float(plan["duration_s"])
    if not records:
        raise ValueError(f"{org}: no host manifests found")
    t0 = min(starts)   # one window grid per org; hosts start within seconds
    conn = read_json_log(org_dir / "zeek" / "conn.log")
    # The storage server is shared across orgs, so receipts live in one folder at
    # the run root, not per org. Per host remote paths (backup-root/<host>/...) keep
    # the orgs from colliding. Fall back to the per org folder for older layouts.
    storage = run_dir / "storage"
    if not storage.exists():
        storage = org_dir / "storage"
    return OrgInput(org, records, conn, storage, t0, t0 + duration)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flndr.research", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    ap.add_argument("--orgs", nargs="+", default=["org-a", "org-b", "org-c"])
    ap.add_argument("--model-seed", type=int, default=None,
                    help="classifier seed (fed.seed) for a model seed run; writes report-m<N>/ "
                         "instead of report/. Detector and training rows are unchanged.")
    a = ap.parse_args(argv)

    cfg = with_model_seed(load_config(a.config), a.model_seed)
    orgs = [load_org(a.run_dir, o) for o in a.orgs]
    res = run(orgs, cfg)

    out = a.run_dir / report_dirname(a.model_seed)
    out.mkdir(exist_ok=True)
    res.to_csv(out / "results.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["method", "org_id", "threshold_feasible", "episodes", "episode_recall",
            "candidate_recall", "false_alerts_per_host_day", "precision", "delay_median_s"]
    print(res[cols].to_string(index=False))

    # Negative transfer view: each federated method vs local only, per org
    piv = res.pivot_table(index="org_id", columns="method",
                          values=["episode_recall", "false_alerts_per_host_day"])
    print("\nPer org, by method:\n", piv.to_string())
    print(f"\nResults written to {out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

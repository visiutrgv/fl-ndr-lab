"""Org profiles, the full/late variant, and the multi org research report."""

import json
from pathlib import Path

import pandas as pd
import yaml

from flndr import research
from flndr.scenarios import Runner, make_org_plans
from synth import make_org

PROFILES = Path(__file__).parents[1] / "lab/research/profiles"
RESEARCH_CFG = Path(__file__).parents[1] / "configs/research.yaml"


def test_org_profiles_expand_per_host():
    prof = yaml.safe_load((PROFILES / "org-a.yaml").read_text())
    plans = make_org_plans(prof, "full")
    assert set(plans) == {"org-a-h01", "org-a-h02", "org-a-h03"}
    # Different hosts get different seeds, so their schedules differ
    s1 = [s["planned_at_s"] for s in plans["org-a-h01"]["sessions"]]
    s2 = [s["planned_at_s"] for s in plans["org-a-h02"]["sessions"]]
    assert s1 != s2
    # Every malicious session carries one of the three attack cases
    cases = {s["attack_case"] for s in plans["org-a-h01"]["sessions"] if s["intended_label"] == "malicious"}
    assert cases == {"distinct", "overlapping", "matched"}


def test_late_variant_moves_backup_to_test_only():
    prof = yaml.safe_load((PROFILES / "org-c.yaml").read_text())
    full = make_org_plans(prof, "full")["org-c-h01"]
    late = make_org_plans(prof, "late")["org-c-h01"]
    full_backup = [s["planned_at_s"] for s in full["sessions"] if s["workload"] == "backup_bulk"]
    late_backup = [s["planned_at_s"] for s in late["sessions"] if s["workload"] == "backup_bulk"]
    assert min(full_backup) < 43200           # full: backup runs before test
    assert late_backup and min(late_backup) >= 43200  # late: backup only in the test phase


def test_profiles_reach_the_episode_target():
    # 12 episodes per case per host, 3 hosts: 36 per case per org, >= 30 target
    for name in ["org-a", "org-b", "org-c"]:
        prof = yaml.safe_load((PROFILES / f"{name}.yaml").read_text())
        plans = make_org_plans(prof, "full")
        per_case: dict[str, int] = {}
        for plan in plans.values():
            for s in plan["sessions"]:
                if s["intended_label"] == "malicious":
                    per_case[s["attack_case"]] = per_case.get(s["attack_case"], 0) + 1
        assert all(v >= 30 for v in per_case.values()), (name, per_case)


def _write_org(run_dir: Path, org: str, seed: int):
    """Three hosts sharing one org conn.log, laid out as run-research.sh would."""
    org_dir = run_dir / org
    all_conn = []
    for i, h in enumerate(["h01", "h02", "h03"], 1):
        host_id = f"{org}-{h}"
        recs, conn = make_org(org, f"10.{seed}.{i}.20", 1000.0, 7200, org_dir / "storage",
                              seed=seed * 10 + i, exfil_count=30, exfil_after_s=1500)
        # make_org tags records with org as org_id but host as org-h01; fix host ids
        for r in recs:
            r.host_id = host_id
        hd = org_dir / host_id
        hd.mkdir(parents=True)
        hd.joinpath("manifest.jsonl").write_text("\n".join(r.model_dump_json() for r in recs) + "\n")
        hd.joinpath("run.json").write_text(json.dumps({"run_start_ts": 1000.0}))
        hd.joinpath("plan.yaml").write_text(yaml.safe_dump({"duration_s": 7200}))
        all_conn.append(conn)
    zd = org_dir / "zeek"
    zd.mkdir()
    merged = pd.concat(all_conn, ignore_index=True)
    zd.joinpath("conn.log").write_text("\n".join(json.dumps(r) for r in merged.to_dict("records")) + "\n")


def test_research_report_runs_three_orgs(tmp_path):
    rd = tmp_path / "full-s1"
    for seed, org in enumerate(["org-a", "org-b", "org-c"], 1):
        _write_org(rd, org, seed)
    cfg = yaml.safe_load(RESEARCH_CFG.read_text())
    cfg.update(window_s=60, model="numpy")
    cfg["phases"] = {"warmup": [0, 1800], "train": [1800, 4200],
                     "validation": [4200, 5400], "test": [5400, 7200]}
    cfg["embargo_s"] = 60
    cfg["recall_target"] = 0.8
    cfg["fed"] = {"rounds": 4, "fedavg_local_epochs": 2, "fedrep_head_epochs": 2, "lr": 0.01}
    small = tmp_path / "cfg.yaml"
    small.write_text(yaml.safe_dump(cfg))

    assert research.main([str(rd), "--config", str(small)]) == 0
    res = pd.read_csv(rd / "report/results.csv")
    assert set(res["method"]) == {"local", "fedavg", "fedrep"}
    assert set(res["org_id"]) == {"org-a", "org-b", "org-c"}
    assert (res["candidate_recall"] >= res["episode_recall"]).all()


def test_smoke_profiles_expand():
    for org in ["a", "b", "c"]:
        prof = yaml.safe_load((PROFILES / f"org-{org}-smoke.yaml").read_text())
        plans = make_org_plans(prof, "full")
        assert len(plans) == 2
        for plan in plans.values():
            assert plan["duration_s"] == 1200
            mal = [s for s in plan["sessions"] if s["intended_label"] == "malicious"]
            assert len(mal) >= 15
            assert all(s["planned_at_s"] >= 300 for s in mal)   # none in warm-up

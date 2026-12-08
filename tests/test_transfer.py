"""flndr.transfer: target from the late deployment, peers from the full one."""

import json
from pathlib import Path

import pandas as pd
import yaml

from flndr import research, transfer
from synth import make_org

RESEARCH_CFG = Path(__file__).parents[1] / "configs/research.yaml"


def _write_org(run_dir: Path, org: str, seed: int):
    org_dir = run_dir / org
    host_id = f"{org}-h01"
    recs, conn = make_org(org, f"10.{seed}.1.20", 1000.0, 7200, run_dir / "storage",
                          seed=seed * 10 + 1, exfil_count=30, exfil_after_s=1500)
    hd = org_dir / host_id
    hd.mkdir(parents=True)
    hd.joinpath("manifest.jsonl").write_text("\n".join(r.model_dump_json() for r in recs) + "\n")
    hd.joinpath("run.json").write_text(json.dumps({"run_start_ts": 1000.0}))
    hd.joinpath("plan.yaml").write_text(yaml.safe_dump({"duration_s": 7200}))
    zd = org_dir / "zeek"
    zd.mkdir()
    zd.joinpath("conn.log").write_text("\n".join(json.dumps(r) for r in conn.to_dict("records")) + "\n")


def _small_cfg(tmp_path: Path) -> Path:
    cfg = yaml.safe_load(RESEARCH_CFG.read_text())
    cfg.update(window_s=60, model="numpy", recall_target=0.8, embargo_s=60)
    cfg["phases"] = {"warmup": [0, 1800], "train": [1800, 4200],
                     "validation": [4200, 5400], "test": [5400, 7200]}
    cfg["fed"] = {"rounds": 4, "fedavg_local_epochs": 2, "fedrep_head_epochs": 2, "lr": 0.01}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_transfer_mixes_deployments_and_checks_local(tmp_path, capsys):
    runs = tmp_path / "runs"
    # Different data in the two deployments, so mixing them is observable
    for seed, org in enumerate(["org-a", "org-b", "org-c"], 1):
        _write_org(runs / "full-s1", org, seed)
        _write_org(runs / "late-s1", org, seed + 3)
    cfg = _small_cfg(tmp_path)
    assert research.main([str(runs / "full-s1"), "--config", str(cfg)]) == 0
    assert research.main([str(runs / "late-s1"), "--config", str(cfg)]) == 0

    assert transfer.main([str(runs), "--seeds", "s1", "--targets", "org-c", "--config", str(cfg)]) == 0
    out = runs / "transfer-c-s1" / "report"
    res = pd.read_csv(out / "results.csv")
    late = pd.read_csv(runs / "late-s1" / "report" / "results.csv")
    full = pd.read_csv(runs / "full-s1" / "report" / "results.csv")

    def local(df, org):
        return df[(df["org_id"] == org) & (df["method"] == "local")].iloc[0]

    # Target comes from late, peers from full: local rows match the source deployment
    for col in ["episodes", "episodes_detected", "false_alerts"]:
        assert local(res, "org-c")[col] == local(late, "org-c")[col]
        assert local(res, "org-a")[col] == local(full, "org-a")[col]
    assert "local row matches" in capsys.readouterr().out

    pc = pd.read_csv(out / "per_case.csv")
    assert set(pc["method"]) == {"local", "fedavg", "fedrep"}
    tgt = res[res["org_id"] == "org-c"].set_index("method")
    for m, g in pc.groupby("method"):
        assert g["episodes"].sum() == tgt.at[m, "episodes"]
        assert g["detected"].sum() == tgt.at[m, "episodes_detected"]


def test_local_check_catches_a_mismatch(tmp_path):
    late = tmp_path / "late.csv"
    pd.DataFrame([{"org_id": "org-c", "method": "local", "episodes": 10,
                   "episodes_detected": 9, "false_alerts": 4, "host_days": 0.5}]).to_csv(late, index=False)
    res = pd.DataFrame([{"org_id": "org-c", "method": "local", "episodes": 10,
                         "episodes_detected": 8, "false_alerts": 4, "host_days": 0.5}])
    ok, msg = transfer.check_local(res, "org-c", late)
    assert not ok and "DIFFERS" in msg


def test_model_seed_writes_its_own_report_and_checks_against_it(tmp_path, capsys):
    runs = tmp_path / "runs"
    for seed, org in enumerate(["org-a", "org-b", "org-c"], 1):
        _write_org(runs / "full-s1", org, seed)
        _write_org(runs / "late-s1", org, seed + 3)
    cfg = _small_cfg(tmp_path)
    assert research.main([str(runs / "late-s1"), "--config", str(cfg)]) == 0
    assert research.main([str(runs / "late-s1"), "--config", str(cfg), "--model-seed", "1"]) == 0
    assert (runs / "late-s1" / "report" / "results.csv").exists()
    assert (runs / "late-s1" / "report-m1" / "results.csv").exists()

    assert transfer.main([str(runs), "--seeds", "s1", "--targets", "org-c",
                          "--config", str(cfg), "--model-seed", "1"]) == 0
    assert (runs / "transfer-c-s1" / "report-m1" / "results.csv").exists()
    assert not (runs / "transfer-c-s1" / "report").exists()      # seed 0 output untouched
    assert "report-m1/results.csv" in capsys.readouterr().out


def test_with_model_seed_changes_only_the_classifier_seed():
    cfg = research.load_config(RESEARCH_CFG)
    m2 = research.with_model_seed(cfg, 2)
    assert m2.fed.seed == 2 and cfg.fed.seed == 0
    assert m2.detector == cfg.detector and m2.fed.rounds == cfg.fed.rounds
    assert research.with_model_seed(cfg, None) is cfg

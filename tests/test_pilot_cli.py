"""The Milestone 1 report runs on a run folder laid out like the pilot stack writes it."""

import json
from pathlib import Path

import yaml

from flndr import pilot
from synth import make_org

CONFIG = Path(__file__).parents[1] / "configs/pilot.yaml"


def test_pilot_report(tmp_path):
    rd = tmp_path / "pilot-test"
    recs, conn = make_org("org-a", "172.30.0.20", 1000.0, 7200, rd / "storage", seed=5,
                          exfil_count=16, exfil_after_s=1800)
    (rd / "client").mkdir(parents=True)
    (rd / "zeek").mkdir()
    plan = {"plan_id": "pilot-test", "org_id": "org-a", "host_id": "org-a-h01",
            "duration_s": 7200, "sessions": [{"session_id": r.session_id} for r in recs]}
    (rd / "client/plan.yaml").write_text(yaml.safe_dump(plan))
    (rd / "client/run.json").write_text(json.dumps({"run_start_ts": 1000.0}))
    (rd / "client/manifest.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in recs) + "\n")
    (rd / "zeek/conn.log").write_text(
        "\n".join(json.dumps(row) for row in conn.to_dict("records")) + "\n")

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["fed"]["rounds"] = 5
    small = tmp_path / "cfg.yaml"
    small.write_text(yaml.safe_dump(cfg))

    assert pilot.main([str(rd), "--config", str(small)]) == 0
    for f in ["ledger.csv", "windows.csv", "results.csv", "trace.md"]:
        assert (rd / "report" / f).is_file()
    trace = (rd / "report/trace.md").read_text()
    assert "malicious window" in trace and "benign window" in trace
    assert "files matched by SHA-256" in trace
    assert "kind `exfil`" in trace and "kind `backup`" in trace
    assert "3 of 3 files matched" in trace

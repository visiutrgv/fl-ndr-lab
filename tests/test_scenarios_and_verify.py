import hashlib
from pathlib import Path

import pandas as pd
import yaml

from flndr import scenarios
from flndr.manifest import SessionRecord, load_manifest, missing_sessions
from flndr.verify import VerifyConfig, verify
from flndr.zeek import normalize_conn
from synth import STORAGE_IP, STORAGE_PORT, make_org

PROFILE = Path(__file__).parents[1] / "lab/pilot/profiles/pilot-a.yaml"


def test_plan_is_deterministic_and_labeled():
    prof = yaml.safe_load(PROFILE.read_text())
    a, b = scenarios.make_plan(prof), scenarios.make_plan(prof)
    assert a == b
    mal = [s for s in a["sessions"] if s["intended_label"] == "malicious"]
    assert len(mal) == 16
    assert len({s["episode_id"] for s in mal}) == 16
    assert all(s["planned_at_s"] >= 1800 for s in mal), "attacks stay out of warm-up"
    assert len({s["session_id"] for s in a["sessions"]}) == len(a["sessions"])


def test_dry_run_manifest_validates(tmp_path):
    plan = scenarios.make_plan(yaml.safe_load(PROFILE.read_text()))
    scenarios.Runner(plan, tmp_path, dry_run=True).run()
    recs = load_manifest(tmp_path / "manifest.jsonl")
    assert len(recs) == len(plan["sessions"])
    assert missing_sessions(plan, recs) == []
    assert missing_sessions(plan, recs[:-3]) == [s["session_id"] for s in plan["sessions"][-3:]]


def _one(kind="backup", label="benign", status="completed", **kw):
    base = dict(plan_id="p", session_id=kw.pop("sid", "s1"), org_id="org-a", host_id="h1",
                client_ip="172.30.0.20", kind=kind, workload="w", intended_label=label,
                attack_case="distinct" if label == "malicious" else None,
                episode_id="e1" if label == "malicious" else None, account="backup",
                planned_ts=100.0, start_ts=100.0, end_ts=110.0,
                exit_code=0 if status == "completed" else 1, runner_status=status,
                server_ip=STORAGE_IP, server_port=STORAGE_PORT,
                remote_path="backup-root/h1/s1",
                files=[{"name": "a.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}],
                bytes_expected=1000)
    base.update(kw)
    return SessionRecord.model_validate(base)


def _flow(ts=100.5, orig=1100, **kw):
    row = {"ts": ts, "uid": "C1", "id.orig_h": "172.30.0.20", "id.orig_p": 50000,
           "id.resp_h": STORAGE_IP, "id.resp_p": STORAGE_PORT, "proto": "tcp", "duration": 9.0,
           "orig_bytes": orig, "resp_bytes": 500, "conn_state": "SF", "missed_bytes": 0}
    row.update(kw)
    return row


def _storage(tmp_path, content=b"abc", rel="backup-root/h1/s1/a.bin"):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return tmp_path


def test_verified_benign(tmp_path):
    ledger, flows = verify([_one()], normalize_conn(pd.DataFrame([_flow()])), _storage(tmp_path))
    assert ledger.loc[0, "status"] == "verified"
    assert flows.loc[0, "flow_label"] == "benign"


def test_receipt_mismatch_is_uncertain(tmp_path):
    ledger, flows = verify([_one(label="malicious")], normalize_conn(pd.DataFrame([_flow()])),
                           _storage(tmp_path, content=b"xyz"))
    assert ledger.loc[0, "status"] == "uncertain"
    assert "receipt_mismatch" in ledger.loc[0, "reasons"]
    assert flows.loc[0, "flow_label"] == "uncertain"


def test_failed_attack_without_traffic_is_failed_not_benign(tmp_path):
    ledger, _ = verify([_one(label="malicious", status="client_error")],
                       normalize_conn(pd.DataFrame([_flow(ts=500)])), _storage(tmp_path))
    assert ledger.loc[0, "status"] == "failed"
    assert ledger.loc[0, "observed_label"] is None


def test_failed_attack_with_traffic_is_attempted(tmp_path):
    ledger, flows = verify([_one(label="malicious", status="client_error")],
                           normalize_conn(pd.DataFrame([_flow()])), _storage(tmp_path))
    assert ledger.loc[0, "status"] == "attempted"
    assert flows.loc[0, "flow_label"] == "attempted"


def test_byte_shortfall_and_no_traffic(tmp_path):
    led, _ = verify([_one()], normalize_conn(pd.DataFrame([_flow(orig=100)])), _storage(tmp_path))
    assert "byte_shortfall" in led.loc[0, "reasons"]
    led, _ = verify([_one()], normalize_conn(pd.DataFrame([_flow(ts=900)])), _storage(tmp_path))
    assert "no_traffic" in led.loc[0, "reasons"]


def test_overlapping_sessions_are_ambiguous(tmp_path):
    a = _one(sid="s1")
    b = _one(sid="s2", start_ts=102.0, end_ts=112.0, remote_path="backup-root/h1/s2")
    _storage(tmp_path, rel="backup-root/h1/s2/a.bin")
    ledger, flows = verify([a, b], normalize_conn(pd.DataFrame([_flow(ts=103)])), _storage(tmp_path),
                           cfg=VerifyConfig(pad_s=5))
    assert set(ledger["status"]) == {"uncertain"}
    assert flows.loc[0, "flow_label"] == "uncertain"


def test_unattributed_flow_is_not_benign(tmp_path):
    stray = _flow(ts=5000, uid="C9", **{"id.resp_h": "10.9.9.9"})
    _, flows = verify([_one()], normalize_conn(pd.DataFrame([_flow(), stray])), _storage(tmp_path))
    assert flows.set_index("uid").loc["C9", "flow_label"] == "unattributed"


def test_synthetic_org_mostly_verifies(tmp_path):
    recs, conn = make_org("org-a", "172.30.0.20", 0.0, 3600, tmp_path, seed=1)
    ledger, _ = verify(recs, normalize_conn(conn), tmp_path)
    share = (ledger["status"] == "verified").mean()
    assert share > 0.9, ledger["reasons"].value_counts()


def test_back_to_back_sessions_resolve_by_actual_interval(tmp_path):
    # pilot-001 case: an exfiltration started 2 s after a backup ended. Padding makes
    # its flows match both sessions; the actual intervals don't overlap.
    a = _one(sid="s1", start_ts=100.0, end_ts=110.0)
    b = _one(sid="s2", start_ts=112.0, end_ts=120.0, remote_path="backup-root/h1/s2")
    _storage(tmp_path, rel="backup-root/h1/s2/a.bin")
    flows = pd.DataFrame([_flow(ts=101, uid="Ca"), _flow(ts=113, uid="Cb")])
    ledger, out = verify([a, b], normalize_conn(flows), _storage(tmp_path), cfg=VerifyConfig(pad_s=5))
    assert list(ledger["status"]) == ["verified", "verified"]
    assert dict(zip(out["uid"], out["session_id"])) == {"Ca": "s1", "Cb": "s2"}


def test_small_capture_gap_is_a_warning_large_gap_excludes(tmp_path):
    small = _flow(missed_bytes=5)        # 5 of 1600 bytes, under 1%
    led, _ = verify([_one()], normalize_conn(pd.DataFrame([small])), _storage(tmp_path))
    assert led.loc[0, "status"] == "verified" and led.loc[0, "warnings"] == "capture_loss_minor"
    big = _flow(missed_bytes=400)
    led, _ = verify([_one()], normalize_conn(pd.DataFrame([big])), _storage(tmp_path))
    assert led.loc[0, "status"] == "uncertain" and "capture_loss" in led.loc[0, "reasons"]

"""Milestone 1 report for one pilot run.

    python -m flndr.pilot runs/pilot-001 --config configs/pilot.yaml

Expects the run folder layout from lab/pilot/compose.yaml:

    runs/<id>/client/plan.yaml, manifest.jsonl, run.json
    runs/<id>/storage/        what the WebDAV server received
    runs/<id>/zeek/conn.log   Zeek JSON output for runs/<id>/captures/pilot.pcap

Writes runs/<id>/report/: ledger.csv, windows.csv, results.csv, trace.md.
Milestone 1 passes when trace.md links a feature row back to every evidence source
and the ledger shows no unexplained exclusions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from .detector import DetectorConfig
from .experiment import ExperimentConfig, OrgInput, prepare_org, run
from .features import FeatureConfig
from .fed.reference import FedConfig
from .manifest import load_manifest
from .splits import PhasePlan, phase_report
from .verify import VerifyConfig, summarize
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
        methods=tuple(c.get("methods", ["local"])),
        model=c.get("model", "numpy"),
        hidden=tuple(c.get("hidden", [64, 32])),
    )


def _trace(st, records, conn) -> str:
    """Follow one malicious and one benign window back to every evidence source."""
    out = ["# Evidence trace", ""]
    by_id = {r.session_id: r for r in records}
    # Show the session that makes the window interesting: an exfiltration for a
    # malicious window, a backup for a benign one (both have server side evidence)
    for label, kind in [("malicious", "exfil"), ("benign", "backup")]:
        def pick(ids: str):
            return next((sid for sid in ids.split(",") if sid in by_id and by_id[sid].kind == kind), None)
        cand = st.windows[(st.windows["label"] == label) & (st.windows["session_ids"] != "")]
        cand = cand.assign(sid=cand["session_ids"].map(pick)).dropna(subset=["sid"])
        if cand.empty:
            out.append(f"No {label} window with a {kind} session found.\n")
            continue
        w = cand.iloc[len(cand) // 2]
        sid = w["sid"]
        r = by_id[sid]
        led = st.ledger.set_index("session_id").loc[sid]
        uids = conn.loc[(conn["id.orig_h"] == r.client_ip) & (conn["id.resp_h"] == r.server_ip)
                        & (conn["ts"] >= r.start_ts - 5) & (conn["ts"] <= r.end_ts + 5), "uid"]
        out += [
            f"## {label} window {w['window_idx']} ({w['phase']})",
            f"- feature row: host `{w['host_id']}`, window start {w['window_start']:.0f}, "
            f"log_out_bytes {w['log_out_bytes']:.2f}, conn_count {w['conn_count']:.0f}",
            f"- manifest session: `{sid}` kind `{r.kind}`, intended `{r.intended_label}`, "
            f"episode `{r.episode_id}`",
            f"- client evidence: runner `{r.runner_status}`, exit {r.exit_code}, log `{getattr(r, 'client_log', None)}`",
            f"- server evidence: {int(led['files_matched'])} of {int(led['files_checked'])} files matched by SHA-256",
            f"- network evidence: Zeek uids {', '.join(uids.astype(str).tolist()[:6])}; "
            f"flow out bytes {led['flow_out_bytes']:.0f} vs payload {r.bytes_expected}",
            f"- verifier: status `{led['status']}`, reasons `{led['reasons'] or 'none'}`, "
            f"warnings `{led.get('warnings') or 'none'}`",
            "",
        ]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flndr.pilot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    a = ap.parse_args(argv)

    rd = a.run_dir
    cfg = load_config(a.config)
    plan = yaml.safe_load((rd / "client/plan.yaml").read_text())
    meta = json.loads((rd / "client/run.json").read_text())
    records = load_manifest(rd / "client/manifest.jsonl")
    conn = read_json_log(rd / "zeek/conn.log")
    t0 = meta["run_start_ts"]
    org = OrgInput(plan["org_id"], records, conn, rd / "storage", t0, t0 + plan["duration_s"], plan)

    out = rd / "report"
    out.mkdir(exist_ok=True)
    st = prepare_org(org, cfg)
    st.ledger.to_csv(out / "ledger.csv", index=False)
    st.windows.assign(candidate=st.candidate).to_csv(out / "windows.csv", index=False)
    (out / "trace.md").write_text(_trace(st, records, conn))
    res = run([org], cfg)
    res.to_csv(out / "results.csv", index=False)

    pd.set_option("display.width", 200)
    print("Sessions by status:\n", summarize(st.ledger).to_string(index=False), "\n")
    print("Windows by phase and label:\n", phase_report(st.windows).to_string(index=False), "\n")
    excluded = st.ledger[st.ledger["status"] != "verified"]
    if len(excluded):
        print("Excluded sessions:\n", excluded[["session_id", "kind", "status", "reasons"]]
              .to_string(index=False), "\n")
    warned = (st.ledger[st.ledger["warnings"].fillna("") != ""]
              if "warnings" in st.ledger else st.ledger.iloc[0:0])
    if len(warned):
        print("Verified with warnings:\n", warned[["session_id", "kind", "warnings", "missed_bytes"]]
              .to_string(index=False), "\n")
    print("Preparation:", st.reports, "\n")
    print(res[["method", "threshold_feasible", "val_episodes", "episodes", "episode_recall",
               "candidate_recall", "false_alerts_per_host_day", "precision",
               "delay_median_s"]].to_string(index=False))
    print(f"\nReport written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Label verification.

The scenario runner says what each session *intended* to do. This module decides
what actually happened, from three independent sources:

1. client evidence: runner status and exit code
2. server evidence: files received by the storage service, checked by SHA-256
3. network evidence: Zeek connections joined to the session by endpoints and time

No detector output is ever used as a label.

Session status values:

- ``verified``   all evidence agrees; observed label = intended label
- ``attempted``  malicious session that failed on the client but put traffic on the wire.
                 Kept apart from successful attacks (the CIC-IDS2017 lesson)
- ``failed``     client or runner failure with no traffic. Excluded, kept in the ledger
- ``uncertain``  evidence missing or contradictory. Excluded, reasons recorded
- ``missing``    planned but no manifest record at all

Flow labels: ``benign``, ``malicious``, ``attempted``, ``uncertain`` or ``unattributed``
(no session claims the flow). Unattributed flows are never assumed benign.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .manifest import SessionRecord, missing_sessions

TRANSFER_KINDS = {"backup", "sync", "exfil"}


@dataclass(frozen=True)
class VerifyConfig:
    pad_s: float = 5.0              # time slack around a session when joining flows
    min_byte_fraction: float = 0.95  # flow bytes must reach this share of the payload
    # Zeek missed_bytes are gaps in the capture. Byte counts stay correct (Zeek takes
    # them from TCP sequence numbers), so a small gap is recorded as a warning, not
    # an exclusion. Above this share of the session's bytes, the session is uncertain.
    max_missed_fraction: float = 0.01


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_receipt(records: list[SessionRecord], storage_root: Path | None) -> dict[str, dict]:
    """Server side check. A file later overwritten by another session (sync pools)
    can only be checked for its last writer; earlier writers report it as superseded."""
    out: dict[str, dict] = {}
    if storage_root is None:
        return out
    last_writer: dict[tuple[str, str], str] = {}
    for r in sorted(records, key=lambda r: r.start_ts):
        if r.kind in TRANSFER_KINDS and r.remote_path:
            for f in r.files:
                last_writer[(r.remote_path, f.name)] = r.session_id
    for r in records:
        if r.kind not in TRANSFER_KINDS or not r.remote_path:
            continue
        checked = matched = superseded = 0
        for f in r.files:
            if last_writer.get((r.remote_path, f.name)) != r.session_id:
                superseded += 1
                continue
            checked += 1
            matched += _sha256(Path(storage_root) / r.remote_path / f.name) == f.sha256
        out[r.session_id] = {"files_checked": checked, "files_matched": matched,
                             "files_superseded": superseded}
    return out


def join_flows(records: list[SessionRecord], conn: pd.DataFrame, cfg: VerifyConfig) -> pd.DataFrame:
    """Attach each conn.log row to at most one session.

    A flow matches a session when client IP, server IP and server port agree and the
    flow starts inside [start - pad, end + pad]. When the padding makes a flow match
    two sessions (back to back transfers), the flow goes to the one session whose
    actual [start, end] contains it. Only a flow inside two sessions' actual
    intervals, or inside neither, is marked ambiguous, and those sessions become
    uncertain.
    """
    conn = conn.copy()
    conn["session_id"] = None
    conn["ambiguous"] = False
    by_id = {r.session_id: r for r in records}
    matches: dict[int, list[str]] = {}
    for r in records:
        if not (r.client_ip and r.server_ip and r.server_port):
            continue
        m = (
            (conn["id.orig_h"] == r.client_ip)
            & (conn["id.resp_h"] == r.server_ip)
            & (conn["id.resp_p"] == r.server_port)
            & (conn["ts"] >= r.start_ts - cfg.pad_s)
            & (conn["ts"] <= r.end_ts + cfg.pad_s)
        )
        for idx in conn.index[m]:
            matches.setdefault(idx, []).append(r.session_id)
    for idx, sids in matches.items():
        if len(sids) > 1:
            ts = conn.at[idx, "ts"]
            inside = [s for s in sids if by_id[s].start_ts <= ts <= by_id[s].end_ts]
            if len(inside) == 1:
                sids = inside
        if len(sids) == 1:
            conn.at[idx, "session_id"] = sids[0]
        else:
            conn.at[idx, "ambiguous"] = True
            conn.at[idx, "session_id"] = "|".join(sids)
    return conn


def verify(
    records: list[SessionRecord],
    conn: pd.DataFrame,
    storage_root: Path | None,
    plan: dict | None = None,
    cfg: VerifyConfig = VerifyConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ledger, flows). The ledger has one row per planned or recorded session."""
    receipts = check_receipt(records, storage_root)
    flows = join_flows(records, conn, cfg)

    ambiguous_sids: set[str] = set()
    for s in flows.loc[flows["ambiguous"], "session_id"]:
        ambiguous_sids.update(s.split("|"))

    rows = []
    for r in records:
        mine = flows[(flows["session_id"] == r.session_id) & ~flows["ambiguous"]]
        reasons: list[str] = []
        warnings: list[str] = []
        out_b = float(mine["orig_bytes"].fillna(0).sum())
        in_b = float(mine["resp_bytes"].fillna(0).sum())
        missed = float(mine["missed_bytes"].fillna(0).sum())
        has_traffic = len(mine) > 0 and (out_b + in_b) > 0

        if r.session_id in ambiguous_sids:
            reasons.append("ambiguous_join")
        if missed > 0:
            if missed <= cfg.max_missed_fraction * max(out_b + in_b, 1.0):
                warnings.append("capture_loss_minor")
            else:
                reasons.append("capture_loss")

        if r.runner_status != "completed":
            status = "attempted" if (r.intended_label == "malicious" and has_traffic) else "failed"
            reasons.append(r.runner_status)
        else:
            if not has_traffic:
                reasons.append("no_traffic")
            elif r.kind in TRANSFER_KINDS and r.bytes_expected:
                if out_b < cfg.min_byte_fraction * r.bytes_expected:
                    reasons.append("byte_shortfall")
            elif r.kind == "web" and r.bytes_received:
                if in_b < cfg.min_byte_fraction * r.bytes_received:
                    reasons.append("byte_shortfall")
            rc = receipts.get(r.session_id)
            if r.kind in TRANSFER_KINDS:
                if rc is None:
                    reasons.append("no_server_evidence")
                elif rc["files_matched"] < rc["files_checked"]:
                    reasons.append("receipt_mismatch")
            status = "uncertain" if reasons else "verified"

        rows.append({
            "session_id": r.session_id, "org_id": r.org_id, "host_id": r.host_id,
            "kind": r.kind, "workload": r.workload, "intended_label": r.intended_label,
            "attack_case": r.attack_case, "episode_id": r.episode_id,
            "start_ts": r.start_ts, "end_ts": r.end_ts,
            "status": status, "reasons": ",".join(reasons), "warnings": ",".join(warnings),
            "missed_bytes": missed,
            "observed_label": r.intended_label if status == "verified" else None,
            "flow_count": len(mine), "flow_out_bytes": out_b, "flow_in_bytes": in_b,
            "bytes_expected": r.bytes_expected,
            **{k: v for k, v in (receipts.get(r.session_id) or {}).items()},
        })

    if plan is not None:
        for sid in missing_sessions(plan, records):
            rows.append({"session_id": sid, "status": "missing", "reasons": "no_manifest_record",
                         "observed_label": None})

    ledger = pd.DataFrame(rows)
    status_of = dict(zip(ledger["session_id"], ledger["status"]))
    label_of = dict(zip(ledger["session_id"], ledger["intended_label"]))
    episode_of = dict(zip(ledger["session_id"], ledger.get("episode_id", pd.Series(dtype=object))))

    def flow_label(row) -> str:
        sid = row["session_id"]
        if sid is None:
            return "unattributed"
        if row["ambiguous"]:
            return "uncertain"
        st = status_of.get(sid)
        if st == "verified":
            return label_of[sid]
        if st == "attempted":
            return "attempted"
        return "uncertain"

    flows["flow_label"] = flows.apply(flow_label, axis=1) if len(flows) else pd.Series(dtype=str)
    flows["episode_id"] = [
        episode_of.get(s) if (s is not None and not a) else None
        for s, a in zip(flows["session_id"], flows["ambiguous"])
    ]
    return ledger, flows


def summarize(ledger: pd.DataFrame) -> pd.DataFrame:
    """Counts per kind, intended label and status. Goes in every run report."""
    return (ledger.fillna({"kind": "?", "intended_label": "?"})
            .groupby(["kind", "intended_label", "status"]).size()
            .rename("sessions").reset_index())

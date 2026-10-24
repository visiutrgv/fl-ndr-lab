"""Synthetic fixtures for tests only.

These rows exercise the code paths. They are not lab data and never appear in results.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from flndr.manifest import SessionRecord

STORAGE_IP, STORAGE_PORT = "172.30.0.10", 8443
WEB_IP = "172.30.0.11"


def _file(rng, name, size):
    data = rng.bytes(size)
    return data, {"name": name, "size": size, "sha256": hashlib.sha256(data).hexdigest()}


def make_org(
    org_id: str,
    client_ip: str,
    t0: float,
    duration_s: float,
    storage_root: Path | None,
    seed: int,
    backup_every_s: float = 300,
    backup_bytes: float = 20e6,
    exfil_count: int = 10,
    exfil_after_s: float = 1800,
    exfil_bytes: float = 120e6,
    web_every_s: float = 40,
    has_backup: bool = True,
):
    """Return (records, conn) for one host. Files are tiny on disk; byte counts in
    the manifest and conn rows are the synthetic transfer sizes."""
    rng = np.random.default_rng(seed)
    host_id = f"{org_id}-h01"
    records, conn = [], []
    n = 0

    def add_session(kind, label, start, dur, nbytes, account, episode=None, case=None):
        nonlocal n
        n += 1
        sid = f"{org_id}-s{n:05d}"
        rec = dict(plan_id=f"{org_id}-plan", session_id=sid, org_id=org_id, host_id=host_id,
                   client_ip=client_ip, kind=kind, workload=f"{kind}_wl",
                   intended_label=label, attack_case=case, episode_id=episode,
                   account=account, planned_ts=start, start_ts=start, end_ts=start + dur,
                   exit_code=0, runner_status="completed", server_port=STORAGE_PORT)
        if kind == "web":
            rec.update(server_ip=WEB_IP, bytes_received=int(nbytes))
            conn.append({"ts": start + 0.1, "uid": f"C{sid}", "id.orig_h": client_ip,
                         "id.orig_p": 40000 + n, "id.resp_h": WEB_IP, "id.resp_p": STORAGE_PORT,
                         "proto": "tcp", "service": "ssl", "duration": dur * 0.9,
                         "orig_bytes": 2000, "resp_bytes": int(nbytes * 1.03),
                         "conn_state": "SF", "missed_bytes": 0, "orig_pkts": 20, "resp_pkts": 40})
        else:
            remote = f"{account}-root/{host_id}/{sid}"
            files = []
            for i in range(3):
                data, meta = _file(rng, f"doc_{i:04d}.bin", 256)
                files.append(meta)
                if storage_root is not None:
                    p = Path(storage_root) / remote / meta["name"]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
            rec.update(server_ip=STORAGE_IP, remote_path=remote, files=files,
                       bytes_expected=int(nbytes))
            # A few parallel connections carry the payload
            for c in range(4):
                conn.append({"ts": start + 0.05 * c, "uid": f"C{sid}{c}", "id.orig_h": client_ip,
                             "id.orig_p": 41000 + 10 * n + c, "id.resp_h": STORAGE_IP,
                             "id.resp_p": STORAGE_PORT, "proto": "tcp", "service": "ssl",
                             "duration": dur * 0.95, "orig_bytes": int(nbytes * 1.04 / 4),
                             "resp_bytes": 30000, "conn_state": "SF", "missed_bytes": 0,
                             "orig_pkts": 500, "resp_pkts": 300})
        records.append(SessionRecord.model_validate(rec))

    t = t0 + 5
    while t < t0 + duration_s - 60:
        add_session("web", "benign", t, 0.5, rng.integers(20_000, 2_000_000), None)
        t += web_every_s + rng.uniform(-10, 10)
    if has_backup:
        t = t0 + 60
        while t < t0 + duration_s - 120:
            nb = backup_bytes * rng.uniform(0.6, 1.4)
            add_session("backup", "benign", t + rng.uniform(-20, 20), nb / 2e6, nb, "backup")
            t += backup_every_s
    times = np.sort(rng.uniform(t0 + exfil_after_s, t0 + duration_s - 120, exfil_count))
    for e, t in enumerate(times, 1):
        nb = exfil_bytes * rng.uniform(0.7, 1.3)
        add_session("exfil", "malicious", float(t), 3.0, nb, "drop",
                    episode=f"{org_id}-e{e:03d}", case="distinct")

    records.sort(key=lambda r: r.start_ts)
    return records, pd.DataFrame(conn)

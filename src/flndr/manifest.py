"""Typed manifest records (analysis side).

The scenario runner writes plain JSON lines so the client image needs no extra
packages. Here every record is validated before anything downstream uses it, so a
malformed or truncated manifest fails loudly instead of producing quiet label errors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator


class FileRecord(BaseModel):
    name: str
    size: int
    sha256: str


class SessionRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    plan_id: str
    session_id: str
    org_id: str
    host_id: str
    client_ip: str
    kind: Literal["backup", "sync", "exfil", "web"]
    workload: str
    intended_label: Literal["benign", "malicious"]
    attack_case: Optional[Literal["distinct", "overlapping", "matched"]] = None
    episode_id: Optional[str] = None
    account: Optional[str] = None
    planned_ts: float
    start_ts: float
    end_ts: float
    exit_code: Optional[int]
    runner_status: Literal["completed", "client_error", "runner_error"]
    server_host: Optional[str] = None
    server_ip: Optional[str] = None
    server_port: Optional[int] = None
    remote_path: Optional[str] = None
    files: list[FileRecord] = []
    bytes_expected: Optional[int] = None
    bytes_received: Optional[int] = None
    error: Optional[str] = None

    @model_validator(mode="after")
    def _consistency(self):
        if self.end_ts < self.start_ts:
            raise ValueError(f"{self.session_id}: end_ts before start_ts")
        if self.intended_label == "malicious" and not self.episode_id:
            raise ValueError(f"{self.session_id}: malicious session without episode_id")
        if self.intended_label == "malicious" and self.attack_case is None:
            raise ValueError(f"{self.session_id}: malicious session without attack_case")
        return self


def load_manifest(path: Path | str) -> list[SessionRecord]:
    records, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = SessionRecord.model_validate(json.loads(line))
        except Exception as exc:
            raise ValueError(f"{path}:{n}: invalid manifest record: {exc}") from exc
        if rec.session_id in seen:
            raise ValueError(f"{path}:{n}: duplicate session_id {rec.session_id}")
        seen.add(rec.session_id)
        records.append(rec)
    return records


def missing_sessions(plan: dict, records: list[SessionRecord]) -> list[str]:
    """Planned sessions with no manifest record (runner killed, container restarted)."""
    have = {r.session_id for r in records}
    return [s["session_id"] for s in plan["sessions"] if s["session_id"] not in have]


def to_frame(records: list[SessionRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        d = r.model_dump(exclude={"files"})
        d["file_count"] = len(r.files)
        rows.append(d)
    return pd.DataFrame(rows)

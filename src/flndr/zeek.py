"""Read Zeek JSON logs (``LogAscii::use_json=T``) into DataFrames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CONN_NUMERIC = ["duration", "orig_bytes", "resp_bytes", "missed_bytes",
                "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]

# Connection states that mean the connection never completed normally.
# See the conn_state table in the Zeek conn.log reference.
FAILED_STATES = {"S0", "REJ", "RSTOS0", "RSTRH", "SH", "SHR", "OTH"}


def read_json_log(path: Path | str) -> pd.DataFrame:
    rows = []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def read_conn(path: Path | str, logging_delay_s: float = 0.0) -> pd.DataFrame:
    """Load conn.log and add ``avail_ts``.

    Zeek writes a conn record when the connection ends or times out, not when it
    starts. ``avail_ts`` is the earliest time the record could have reached a
    detector: start + duration + ``logging_delay_s``. Features must be keyed on
    ``avail_ts``, never on ``ts``, or detection looks earlier than it was.

    For connections Zeek closed by inactivity timeout, the real write time is later
    than start + duration. Set ``logging_delay_s`` from a measured pilot value.
    """
    df = read_json_log(path)
    return normalize_conn(df, logging_delay_s)


def normalize_conn(df: pd.DataFrame, logging_delay_s: float = 0.0) -> pd.DataFrame:
    df = df.copy()
    for col in CONN_NUMERIC:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["service", "conn_state", "history"]:
        if col not in df:
            df[col] = None
    df["ts"] = pd.to_numeric(df["ts"])
    df["duration"] = df["duration"].fillna(0.0)
    df["avail_ts"] = df["ts"] + df["duration"] + logging_delay_s
    df["failed"] = df["conn_state"].isin(FAILED_STATES)
    return df.sort_values("avail_ts", kind="stable").reset_index(drop=True)

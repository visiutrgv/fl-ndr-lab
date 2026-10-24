"""Causal host window features.

Each connection is counted in the window in which it became *available*
(``avail_ts``), not the window in which it started. A 20 minute transfer therefore
shows up when Zeek writes its record, which is what a deployed detector would see.
The decision time of a window is its end. Detection delay is measured from there.

History based features (destination novelty, time since last large upload) only
look at earlier windows of the same host. Raw IPs are used locally to compute counts
and familiarity and never appear as model inputs.

Window labels:

- ``malicious``  at least one verified malicious flow
- ``uncertain``  any uncertain or attempted flow, and no verified malicious flow
- ``unknown``    any unattributed flow beyond the allowed tolerance
- ``benign``     only verified benign flows, or no flows at all (idle host)

Only ``benign`` and ``malicious`` windows are used for training and grading.
Every other window is counted and reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "conn_count",
    "log_out_bytes",
    "log_in_bytes",
    "out_in_log_ratio",
    "distinct_dests",
    "log_max_conn_out_bytes",
    "log_mean_duration",
    "log_max_duration",
    "failed_fraction",
    "novel_dests",
    "log_novel_dest_out_bytes",
    "log_out_rate",
    "log_gap_since_large_upload",
]

# Columns that must never reach a model. ``check_no_forbidden_features`` enforces this.
FORBIDDEN_IN_FEATURES = {
    "org_id", "host_id", "host_ip", "window_idx", "window_start", "window_end", "decision_ts",
    "label", "episode_ids", "session_ids", "n_unattributed", "n_uncertain",
    "id.orig_h", "id.resp_h", "id.orig_p", "id.resp_p", "uid", "ts", "avail_ts",
    "session_id", "episode_id", "workload", "scenario", "attack_case", "phase",
}


@dataclass(frozen=True)
class FeatureConfig:
    window_s: float = 300.0
    large_upload_bytes: float = 1_000_000.0
    gap_cap_s: float = 86_400.0      # cap for "time since last large upload"
    unattributed_tolerance: int = 0  # unattributed flows allowed before a window is "unknown"


def build_windows(
    flows: pd.DataFrame,
    hosts: pd.DataFrame,
    t_start: float,
    t_end: float,
    cfg: FeatureConfig = FeatureConfig(),
) -> pd.DataFrame:
    """One row per (host, window) over [t_start, t_end), including idle windows.

    ``hosts`` has columns host_ip, host_id, org_id. ``flows`` is the output of
    ``verify.verify`` (needs avail_ts, flow_label, episode_id, session_id).
    """
    n_windows = int(math.ceil((t_end - t_start) / cfg.window_s))
    out = []
    for h in hosts.itertuples(index=False):
        f = flows[flows["id.orig_h"] == h.host_ip].copy()
        f = f[(f["avail_ts"] >= t_start) & (f["avail_ts"] < t_start + n_windows * cfg.window_s)]
        f["window_idx"] = ((f["avail_ts"] - t_start) // cfg.window_s).astype(int)
        f["dest"] = f["id.resp_h"].astype(str) + ":" + f["id.resp_p"].astype(str)
        f["orig_bytes"] = f["orig_bytes"].fillna(0.0)
        f["resp_bytes"] = f["resp_bytes"].fillna(0.0)
        groups = dict(tuple(f.groupby("window_idx"))) if len(f) else {}

        seen_dests: set[str] = set()
        last_large_upload: float | None = None
        for w in range(n_windows):
            ws = t_start + w * cfg.window_s
            we = ws + cfg.window_s
            g = groups.get(w)
            row = {"org_id": h.org_id, "host_id": h.host_id, "window_idx": w,
                   "window_start": ws, "window_end": we, "decision_ts": we}
            if g is None or len(g) == 0:
                row.update({c: 0.0 for c in FEATURE_COLUMNS})
                gap = cfg.gap_cap_s if last_large_upload is None else min(ws - last_large_upload, cfg.gap_cap_s)
                row["log_gap_since_large_upload"] = math.log1p(gap)
                row.update(label="benign", episode_ids="", session_ids="",
                           n_unattributed=0, n_uncertain=0)
                out.append(row)
                continue

            out_b, in_b = g["orig_bytes"].sum(), g["resp_bytes"].sum()
            dests = set(g["dest"])
            novel = dests - seen_dests
            novel_out = g.loc[g["dest"].isin(novel), "orig_bytes"].sum()
            dur_sum = g["duration"].sum()
            # Gap is measured *before* this window's uploads update the history
            gap = cfg.gap_cap_s if last_large_upload is None else min(ws - last_large_upload, cfg.gap_cap_s)

            row.update({
                "conn_count": float(len(g)),
                "log_out_bytes": math.log1p(out_b),
                "log_in_bytes": math.log1p(in_b),
                "out_in_log_ratio": math.log1p(out_b) - math.log1p(in_b),
                "distinct_dests": float(len(dests)),
                "log_max_conn_out_bytes": math.log1p(g["orig_bytes"].max()),
                "log_mean_duration": math.log1p(g["duration"].mean()),
                "log_max_duration": math.log1p(g["duration"].max()),
                "failed_fraction": float(g["failed"].mean()),
                "novel_dests": float(len(novel)),
                "log_novel_dest_out_bytes": math.log1p(novel_out),
                "log_out_rate": math.log1p(out_b / max(dur_sum, 1.0)),
                "log_gap_since_large_upload": math.log1p(max(gap, 0.0)),
            })

            labels = set(g["flow_label"])
            n_unattr = int((g["flow_label"] == "unattributed").sum())
            n_unc = int(g["flow_label"].isin(["uncertain", "attempted"]).sum())
            if "malicious" in labels:
                label = "malicious"
            elif n_unc:
                label = "uncertain"
            elif n_unattr > cfg.unattributed_tolerance:
                label = "unknown"
            else:
                label = "benign"
            eps = sorted({e for e in g["episode_id"].dropna() if e})
            sids = sorted({s for s in g["session_id"].dropna() if s})
            row.update(label=label, episode_ids=",".join(eps), session_ids=",".join(sids),
                       n_unattributed=n_unattr, n_uncertain=n_unc)
            out.append(row)

            # Update history only after the window's features are final
            seen_dests |= dests
            big = g.loc[g["orig_bytes"] >= cfg.large_upload_bytes, "avail_ts"]
            if len(big):
                last_large_upload = float(big.max())

    return pd.DataFrame(out)


def feature_matrix(windows: pd.DataFrame) -> np.ndarray:
    check_no_forbidden_features(FEATURE_COLUMNS)
    return windows[FEATURE_COLUMNS].to_numpy(dtype=np.float64)


def check_no_forbidden_features(columns) -> None:
    bad = set(columns) & FORBIDDEN_IN_FEATURES
    if bad:
        raise ValueError(f"identifier or label columns in model input: {sorted(bad)}")


class TrainOnlyScaler:
    """Standardize with statistics from training rows only, with fixed clipping.

    Fit on one organization's training split. In federated runs, decide in the
    protocol whether each client keeps its own scaler (default) or a shared one.
    """

    def __init__(self, clip: float = 8.0):
        self.clip = clip
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "TrainOnlyScaler":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("scaler used before fit")
        return np.clip((X - self.mean_) / self.std_, -self.clip, self.clip)

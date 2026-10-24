"""Chronological phases and leakage checks.

All organizations share one set of phase boundaries, defined relative to the run
start. Order: warmup, train, validation, adaptation, test. Windows inside an
embargo gap after each boundary are dropped, and any session whose windows land in
two phases is removed from both, so no session sits on both sides of a cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

PHASE_ORDER = ["warmup", "train", "validation", "adaptation", "test"]


@dataclass(frozen=True)
class PhasePlan:
    # name -> [start_offset_s, end_offset_s) relative to run start
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    embargo_s: float = 0.0

    def __post_init__(self):
        names = [n for n in PHASE_ORDER if n in self.bounds]
        prev_end = None
        for n in names:
            a, b = self.bounds[n]
            if b <= a:
                raise ValueError(f"phase {n} has non positive length")
            if prev_end is not None and a < prev_end:
                raise ValueError(f"phase {n} starts before the previous phase ends")
            prev_end = b


def assign_phases(windows: pd.DataFrame, plan: PhasePlan, run_start_ts: float) -> pd.DataFrame:
    """Add a ``phase`` column. Values: a phase name, ``embargo``, ``outside`` or ``conflict``."""
    w = windows.copy()
    rel_s = w["window_start"] - run_start_ts
    rel_e = w["window_end"] - run_start_ts
    w["phase"] = "outside"
    for name in PHASE_ORDER:
        if name not in plan.bounds:
            continue
        a, b = plan.bounds[name]
        inside = (rel_s >= a) & (rel_e <= b)
        in_embargo = inside & (rel_s < a + plan.embargo_s)
        w.loc[inside & ~in_embargo, "phase"] = name
        w.loc[in_embargo, "phase"] = "embargo"

    # Sessions spanning two phases: drop every window that holds them
    sess = (w.assign(sid=w["session_ids"].str.split(","))
              .explode("sid").query("sid != '' and sid == sid"))
    multi = sess.groupby("sid")["phase"].nunique()
    crossing = set(multi[multi > 1].index)
    if crossing:
        hit = w["session_ids"].apply(lambda s: bool(set(filter(None, s.split(","))) & crossing))
        w.loc[hit, "phase"] = "conflict"
    w.attrs["crossing_sessions"] = sorted(crossing)
    return w


def check_no_leakage(windows: pd.DataFrame) -> None:
    """Fail if any session or attack episode appears in more than one usable phase."""
    usable = windows[windows["phase"].isin(PHASE_ORDER)]
    for col in ["session_ids", "episode_ids"]:
        exploded = (usable.assign(k=usable[col].str.split(","))
                    .explode("k").query("k != '' and k == k"))
        n = exploded.groupby("k")["phase"].nunique()
        bad = n[n > 1]
        if len(bad):
            raise AssertionError(f"{col} in more than one phase: {list(bad.index)[:5]}")
    # Chronology: every phase ends before the next begins, per host
    for host, g in usable.groupby("host_id"):
        last_end = None
        for name in PHASE_ORDER:
            p = g[g["phase"] == name]
            if p.empty:
                continue
            if last_end is not None and p["window_start"].min() < last_end:
                raise AssertionError(f"{host}: phase {name} overlaps an earlier phase")
            last_end = p["window_end"].max()


def phase_report(windows: pd.DataFrame) -> pd.DataFrame:
    return windows.groupby(["org_id", "phase", "label"]).size().rename("windows").reset_index()

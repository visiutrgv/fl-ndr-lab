"""Grading on held-out windows.

Definitions follow docs/protocol.md:

- false alerts per host day: benign windows that alert / (monitored host hours / 24)
- end to end episode recall: verified malicious episodes with a qualifying alert / all
  verified malicious episodes, including episodes the candidate stage missed
- candidate recall: episodes with at least one candidate window / all episodes.
  This is the upper bound on end to end recall
- precision: malicious windows that alert / all alerting windows (benign + malicious)
- detection delay: first qualifying alert decision time minus episode start.
  Undetected episodes are reported as a count, never dropped from the table

A qualifying alert is an alert on a window that contains the episode's flows, at a
decision time no later than ``qualify_s`` after the episode ends, plus one window
(the window that receives the episode's last Zeek record).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def grade(
    windows: pd.DataFrame,
    alert: np.ndarray,
    candidate: np.ndarray,
    episodes: pd.DataFrame,
    window_s: float,
    qualify_s: float = 0.0,
) -> dict:
    """``windows``: test windows for one organization (all labels, all hosts).
    ``episodes``: episode_id, start_ts, end_ts for verified malicious episodes in scope.
    """
    w = windows.assign(alert=alert, candidate=candidate)
    graded = w[w["label"].isin(["benign", "malicious"])]
    benign = graded[graded["label"] == "benign"]
    malicious = graded[graded["label"] == "malicious"]

    # Monitored time counts every window in scope, including excluded ones
    host_hours = len(w) * window_s / 3600.0
    fa = int(benign["alert"].sum())
    n_alerts = int(graded["alert"].sum())

    ex = (graded.assign(ep=graded["episode_ids"].str.split(","))
                .explode("ep").query("ep != '' and ep == ep"))
    ep = episodes.set_index("episode_id")
    detected, cand_hit, delays = {}, {}, {}
    for eid in ep.index:
        rows = ex[ex["ep"] == eid]
        end = ep.at[eid, "end_ts"]
        q = rows[rows["alert"] & (rows["decision_ts"] <= end + qualify_s + window_s)]
        detected[eid] = len(q) > 0
        cand_hit[eid] = bool(rows["candidate"].any())
        if detected[eid]:
            delays[eid] = float(q["decision_ts"].min() - ep.at[eid, "start_ts"])

    n_ep = len(ep)
    return {
        "host_days": host_hours / 24.0,
        "benign_windows": len(benign),
        "malicious_windows": len(malicious),
        "excluded_windows": int(len(w) - len(graded)),
        "false_alerts": fa,
        "false_alerts_per_host_day": fa / (host_hours / 24.0) if host_hours else float("nan"),
        "episodes": n_ep,
        "episodes_detected": int(sum(detected.values())),
        "episode_recall": sum(detected.values()) / n_ep if n_ep else float("nan"),
        "candidate_recall": sum(cand_hit.values()) / n_ep if n_ep else float("nan"),
        "precision": int(malicious["alert"].sum()) / n_alerts if n_alerts else float("nan"),
        "delay_median_s": float(np.median(list(delays.values()))) if delays else float("nan"),
        "delay_max_s": float(max(delays.values())) if delays else float("nan"),
        "undetected_episodes": sorted(e for e, d in detected.items() if not d),
        "per_episode": pd.DataFrame({
            "episode_id": list(ep.index),
            "detected": [detected[e] for e in ep.index],
            "reached_candidate": [cand_hit[e] for e in ep.index],
            "delay_s": [delays.get(e, np.nan) for e in ep.index],
        }),
    }


def bootstrap_recall_ci(detected: np.ndarray, n_boot: int = 2000, seed: int = 0,
                        alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI by resampling *episodes*, never windows (windows are not independent).

    With few episodes prefer the exact Clopper-Pearson interval; this helper exists
    for comparisons that combine episodes across deployments.
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(detected, dtype=float)
    stats = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))

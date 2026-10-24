import math

import numpy as np
import pandas as pd

from flndr.metrics import grade
from flndr.thresholds import select_threshold


def _val(scores, labels, eps):
    return pd.DataFrame({"label": labels, "episode_ids": eps}), np.asarray(scores, dtype=float)


def test_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 300
    labels = np.where(rng.random(n) < 0.2, "malicious", "benign")
    eps = [f"e{rng.integers(0, 25)}" if l == "malicious" else "" for l in labels]
    scores = rng.random(n) + (labels == "malicious") * 0.3
    w, s = _val(scores, labels, eps)
    for target in [0.5, 0.8, 0.95, 1.0]:
        res = select_threshold(w, s, target)
        # brute force: highest candidate threshold meeting the target
        best = None
        for t in np.unique(s):
            ep_max = pd.Series(s).groupby(pd.Series(eps)).max().drop("", errors="ignore")
            if (ep_max >= t).mean() >= target:
                best = t if best is None else max(best, t)
        assert math.isclose(res.threshold, best)
        assert res.feasible and res.val_episode_recall >= target


def test_threshold_infeasible_when_candidate_stage_misses():
    w, s = _val([0.9, -np.inf, 0.1], ["malicious", "malicious", "benign"], ["e1", "e2", ""])
    res = select_threshold(w, s, 1.0)
    assert not res.feasible
    assert res.val_episode_recall == 0.5


def test_grade_counts_candidate_misses_and_delay():
    win = pd.DataFrame({
        "host_id": "h1",
        "label": ["benign", "benign", "malicious", "malicious", "benign", "uncertain"],
        "episode_ids": ["", "", "e1", "e2", "", ""],
        "decision_ts": [60, 120, 180, 240, 300, 360],
    })
    alert = np.array([True, False, True, False, False, True])
    cand = np.array([True, False, True, False, False, True])
    eps = pd.DataFrame({"episode_id": ["e1", "e2"], "start_ts": [130, 200], "end_ts": [140, 210]})
    g = grade(win, alert, cand, eps, window_s=60)
    assert g["false_alerts"] == 1
    assert g["excluded_windows"] == 1
    assert g["episode_recall"] == 0.5 and g["candidate_recall"] == 0.5
    assert g["undetected_episodes"] == ["e2"]
    assert g["precision"] == 0.5
    assert g["delay_median_s"] == 50
    assert math.isclose(g["false_alerts_per_host_day"], 1 / (6 * 60 / 3600 / 24))

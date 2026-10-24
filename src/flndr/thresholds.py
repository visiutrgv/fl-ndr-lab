"""Per organization alert threshold for a common recall requirement.

Recall here is episode recall on validation data: an episode counts as detected if
any of its windows scores at or above the threshold. Windows that never became
candidates carry score ``-inf`` and can never alert, so candidate misses already
limit what any threshold can achieve.

False alerts can only fall as the threshold rises, and recall can only fall too, so
the best threshold is the highest one that still meets the target. That is the k-th
largest per episode maximum score, with k = ceil(target * episodes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    feasible: bool
    target: float
    val_episode_recall: float
    val_false_alert_windows: int
    val_episodes: int


def episode_max_scores(windows: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    w = windows.assign(score=scores)
    ex = (w.assign(ep=w["episode_ids"].str.split(","))
            .explode("ep").query("ep != '' and ep == ep"))
    return ex.groupby("ep")["score"].max()


def select_threshold(windows: pd.DataFrame, scores: np.ndarray, target: float) -> ThresholdResult:
    """``windows`` are this organization's labeled validation windows."""
    ep_max = episode_max_scores(windows, scores)
    benign = (windows["label"] == "benign").to_numpy()
    n_ep = len(ep_max)
    if n_ep == 0:
        raise ValueError("no attack episodes in validation; cannot set a recall based threshold")

    k = max(1, math.ceil(target * n_ep))
    t = float(np.sort(ep_max.to_numpy())[::-1][k - 1])
    feasible = np.isfinite(t)
    if not feasible:
        # Target unreachable: some needed episodes never became candidates.
        # Report it; fall back to the lowest finite score so results are still computed.
        finite = ep_max[np.isfinite(ep_max)]
        t = float(finite.min()) if len(finite) else math.inf
    recall = float((ep_max >= t).mean())
    fa = int((scores[benign] >= t).sum())
    return ThresholdResult(t, bool(feasible), target, recall, fa, n_ep)

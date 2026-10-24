"""Frozen local candidate generator.

Each organization fits an IsolationForest on its own benign warm-up windows and
sets a cutoff from a quantile of warm-up scores. After ``fit`` the detector is
frozen: there is no refit method, and every compared classifier receives exactly the
same candidates. Attacks the detector never flags are pipeline misses and count
against end to end recall.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass(frozen=True)
class DetectorConfig:
    n_estimators: int = 200
    warmup_quantile: float = 0.90   # windows scoring above this warm-up quantile become candidates
    seed: int = 0


class CandidateDetector:
    def __init__(self, cfg: DetectorConfig = DetectorConfig()):
        self.cfg = cfg
        self._model: IsolationForest | None = None
        self.cutoff_: float | None = None

    def fit(self, X_warmup: np.ndarray) -> "CandidateDetector":
        if self._model is not None:
            raise RuntimeError("detector is frozen; create a new one instead of refitting")
        self._model = IsolationForest(n_estimators=self.cfg.n_estimators,
                                      random_state=self.cfg.seed).fit(X_warmup)
        self.cutoff_ = float(np.quantile(self.anomaly_score(X_warmup), self.cfg.warmup_quantile))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Higher means more unusual (negated sklearn score_samples)."""
        if self._model is None:
            raise RuntimeError("detector used before fit")
        return -self._model.score_samples(X)

    def is_candidate(self, X: np.ndarray) -> np.ndarray:
        return self.anomaly_score(X) > self.cutoff_


def classifier_training_rows(
    windows: pd.DataFrame,
    candidate: np.ndarray,
    benign_sample_rate: float,
    seed: int,
) -> np.ndarray:
    """Rows used to train the classifier: all candidate windows plus a seeded sample
    of verified benign windows that did *not* trigger the detector.

    Without the sample, behavior that is familiar to one organization (and so never
    flagged there) would never reach its training data, and federation would have
    nothing to share. Use the same rate and seed rule for every compared method.
    """
    rng = np.random.default_rng(seed)
    labeled = windows["label"].isin(["benign", "malicious"]).to_numpy()
    benign_quiet = labeled & ~candidate & (windows["label"] == "benign").to_numpy()
    sampled = benign_quiet & (rng.random(len(windows)) < benign_sample_rate)
    return (labeled & candidate) | sampled

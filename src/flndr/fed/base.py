"""Model interface and parameter helpers shared by every training method."""

from __future__ import annotations

from typing import Literal, Protocol

import numpy as np

State = dict[str, np.ndarray]
Part = Literal["all", "head", "encoder"]


class Model(Protocol):
    """A binary classifier split into a shared encoder and a local prediction head.

    State keys starting with ``encoder.`` are the shared representation. Keys
    starting with ``head.`` are the prediction head. Nothing else is allowed, so the
    split is explicit and testable.
    """

    def get_state(self) -> State: ...
    def set_state(self, state: State) -> None: ...  # partial states allowed
    def fit(self, X: np.ndarray, y: np.ndarray, *, epochs: int, part: Part,
            lr: float, batch_size: int, pos_weight: float, seed: int) -> None: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


def encoder_part(state: State) -> State:
    return {k: v for k, v in state.items() if k.startswith("encoder.")}


def head_part(state: State) -> State:
    return {k: v for k, v in state.items() if k.startswith("head.")}


def check_state_keys(state: State) -> None:
    bad = [k for k in state if not (k.startswith("encoder.") or k.startswith("head."))]
    if bad:
        raise ValueError(f"state keys outside encoder/head: {bad}")


def weighted_average(states: list[State], weights: list[float]) -> State:
    if not states:
        raise ValueError("nothing to average")
    keys = set(states[0])
    if any(set(s) != keys for s in states):
        raise ValueError("clients sent different parameter sets")
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in sorted(keys)}


def auto_pos_weight(y: np.ndarray) -> float:
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    return neg / pos if pos > 0 else 1.0

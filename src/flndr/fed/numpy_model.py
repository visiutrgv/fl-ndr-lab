"""Small NumPy MLP that follows ``base.Model``.

Two uses: tests of the federation logic on machines without PyTorch, and a
cross check against the PyTorch model. Research runs use ``torch_model.TorchMLP``.
"""

from __future__ import annotations

import numpy as np

from .base import Part, State


def _softplus(z):
    return np.logaddexp(0.0, z)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class NumpyMLP:
    def __init__(self, d_in: int, hidden: tuple[int, ...] = (64, 32), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_layers = len(hidden)
        self.params: State = {}
        prev = d_in
        for i, h in enumerate(hidden):
            self.params[f"encoder.{i}.W"] = rng.normal(0, np.sqrt(2.0 / prev), (prev, h))
            self.params[f"encoder.{i}.b"] = np.zeros(h)
            prev = h
        self.params["head.W"] = rng.normal(0, np.sqrt(1.0 / prev), (prev, 1))
        self.params["head.b"] = np.zeros(1)

    # -- Model interface ---------------------------------------------------
    def get_state(self) -> State:
        return {k: v.copy() for k, v in self.params.items()}

    def set_state(self, state: State) -> None:
        for k, v in state.items():
            if k not in self.params or self.params[k].shape != v.shape:
                raise ValueError(f"unexpected parameter {k}")
            self.params[k] = v.copy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self._forward(X)[0][:, 0])

    def fit(self, X, y, *, epochs: int, part: Part, lr: float, batch_size: int,
            pos_weight: float, seed: int) -> None:
        trainable = [k for k in self.params
                     if part == "all" or k.startswith(f"{part}.")]
        m = {k: np.zeros_like(self.params[k]) for k in trainable}
        v = {k: np.zeros_like(self.params[k]) for k in trainable}
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        rng = np.random.default_rng(seed)
        y = y.astype(np.float64)
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                grads = self._grads(X[idx], y[idx], pos_weight)
                step += 1
                for k in trainable:
                    m[k] = b1 * m[k] + (1 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1 - b2) * grads[k] ** 2
                    mh = m[k] / (1 - b1 ** step)
                    vh = v[k] / (1 - b2 ** step)
                    self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

    # -- internals ---------------------------------------------------------
    def _forward(self, X):
        acts, zs = [X], []
        a = X
        for i in range(self.n_layers):
            z = a @ self.params[f"encoder.{i}.W"] + self.params[f"encoder.{i}.b"]
            zs.append(z)
            a = np.maximum(z, 0.0)
            acts.append(a)
        logits = a @ self.params["head.W"] + self.params["head.b"]
        return logits, acts, zs

    def loss(self, X, y, pos_weight: float) -> float:
        z = self._forward(X)[0][:, 0]
        return float(np.mean(pos_weight * y * _softplus(-z) + (1 - y) * _softplus(z)))

    def _grads(self, X, y, pos_weight):
        logits, acts, zs = self._forward(X)
        z = logits[:, 0]
        n = len(X)
        g = (_sigmoid(z) * ((1 - y) + pos_weight * y) - pos_weight * y)[:, None] / n
        grads = {"head.W": acts[-1].T @ g, "head.b": g.sum(axis=0)}
        da = g @ self.params["head.W"].T
        for i in reversed(range(self.n_layers)):
            dz = da * (zs[i] > 0)
            grads[f"encoder.{i}.W"] = acts[i].T @ dz
            grads[f"encoder.{i}.b"] = dz.sum(axis=0)
            da = dz @ self.params[f"encoder.{i}.W"].T
        return grads

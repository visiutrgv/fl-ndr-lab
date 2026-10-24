"""In-process reference implementations of the compared training methods.

- ``train_local``   each organization trains alone
- ``train_fedavg``  the whole model is averaged every round (global FL baseline)
- ``train_fedrep``  only the encoder is averaged; each organization keeps its head
                    (Collins et al., ICML 2021: per round, train the head with the
                    encoder frozen, then the encoder with the head frozen)
- ``adapt_head``    limited local feedback: fine tune only the head on a small label budget

Training budget: ``local_epochs_equivalent`` keeps the number of passes over local
data comparable across methods. Change it in the run config, not in code.

Aggregation weights default to local training set size. Every aggregation is logged
in ``FedResult.history`` with the exact keys that were averaged, so a test can prove
that FedRep never averaged a head parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .base import Model, auto_pos_weight, check_state_keys, encoder_part, weighted_average


@dataclass(frozen=True)
class ClientData:
    client_id: str
    X: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class FedConfig:
    rounds: int = 30
    fedavg_local_epochs: int = 1
    fedrep_head_epochs: int = 5
    fedrep_encoder_epochs: int = 1
    lr: float = 1e-3
    batch_size: int = 64
    seed: int = 0
    weight_by_samples: bool = True

    @property
    def local_epochs_equivalent(self) -> int:
        return self.rounds * self.fedavg_local_epochs


@dataclass
class FedResult:
    models: dict[str, Model]
    history: list[dict] = field(default_factory=list)


ModelFactory = Callable[[int], Model]   # seed -> fresh model with identical architecture


def _weights(clients, cfg):
    return [len(c.y) if cfg.weight_by_samples else 1.0 for c in clients]


def train_local(make_model: ModelFactory, clients: list[ClientData], cfg: FedConfig) -> FedResult:
    models = {}
    for i, c in enumerate(clients):
        m = make_model(cfg.seed)
        m.fit(c.X, c.y, epochs=cfg.local_epochs_equivalent, part="all", lr=cfg.lr,
              batch_size=cfg.batch_size, pos_weight=auto_pos_weight(c.y), seed=cfg.seed + i)
        models[c.client_id] = m
    return FedResult(models)


def train_fedavg(make_model: ModelFactory, clients: list[ClientData], cfg: FedConfig) -> FedResult:
    glob = make_model(cfg.seed).get_state()
    check_state_keys(glob)
    res = FedResult({})
    local = {c.client_id: make_model(cfg.seed) for c in clients}
    for r in range(cfg.rounds):
        states = []
        for i, c in enumerate(clients):
            m = local[c.client_id]
            m.set_state(glob)
            m.fit(c.X, c.y, epochs=cfg.fedavg_local_epochs, part="all", lr=cfg.lr,
                  batch_size=cfg.batch_size, pos_weight=auto_pos_weight(c.y),
                  seed=cfg.seed + 1000 * r + i)
            states.append(m.get_state())
        glob = weighted_average(states, _weights(clients, cfg))
        res.history.append({"round": r, "aggregated_keys": sorted(glob)})
    for c in clients:
        local[c.client_id].set_state(glob)
    res.models = local
    return res


def train_fedrep(make_model: ModelFactory, clients: list[ClientData], cfg: FedConfig) -> FedResult:
    init = make_model(cfg.seed).get_state()
    check_state_keys(init)
    glob_enc = encoder_part(init)
    # Each client object persists across rounds: that object *is* the local state
    # (head weights) a Flower client must keep in its context between calls.
    local = {c.client_id: make_model(cfg.seed) for c in clients}
    res = FedResult(local)
    for r in range(cfg.rounds):
        encs = []
        for i, c in enumerate(clients):
            m = local[c.client_id]
            m.set_state(glob_enc)                       # receive shared encoder only
            pw = auto_pos_weight(c.y)
            s = cfg.seed + 1000 * r + i
            m.fit(c.X, c.y, epochs=cfg.fedrep_head_epochs, part="head", lr=cfg.lr,
                  batch_size=cfg.batch_size, pos_weight=pw, seed=s)
            m.fit(c.X, c.y, epochs=cfg.fedrep_encoder_epochs, part="encoder", lr=cfg.lr,
                  batch_size=cfg.batch_size, pos_weight=pw, seed=s + 1)
            encs.append(encoder_part(m.get_state()))   # send encoder only
        glob_enc = weighted_average(encs, _weights(clients, cfg))
        res.history.append({"round": r, "aggregated_keys": sorted(glob_enc)})
    for c in clients:
        local[c.client_id].set_state(glob_enc)
        # Final head refit on the final shared encoder, as in FedRep's last round
        local[c.client_id].fit(c.X, c.y, epochs=cfg.fedrep_head_epochs, part="head", lr=cfg.lr,
                               batch_size=cfg.batch_size, pos_weight=auto_pos_weight(c.y),
                               seed=cfg.seed + 999_999)
    return res


def adapt_head(model: Model, X: np.ndarray, y: np.ndarray, *, epochs: int, lr: float,
               batch_size: int, seed: int) -> None:
    """Limited local feedback baseline. Labels must come from the adaptation phase."""
    model.fit(X, y, epochs=epochs, part="head", lr=lr, batch_size=batch_size,
              pos_weight=auto_pos_weight(y), seed=seed)

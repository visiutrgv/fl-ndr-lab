"""PyTorch MLP that follows ``base.Model``: shared encoder plus a one unit prediction head.

Default size is the pilot choice from the architecture draft: input, 64, 32, output.
Install with ``pip install -e '.[torch]'``.

Optimizer state: each ``fit`` call creates a fresh Adam optimizer, matching
``NumpyMLP``. If the protocol later keeps optimizer state across FedRep rounds,
store it per client in the client's persistent state and document it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import Part, State


class _Net(nn.Module):
    def __init__(self, d_in: int, hidden: tuple[int, ...]):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)


class TorchMLP:
    def __init__(self, d_in: int, hidden: tuple[int, ...] = (64, 32), seed: int = 0):
        torch.manual_seed(seed)
        self.net = _Net(d_in, hidden)

    def get_state(self) -> State:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.net.state_dict().items()}

    def set_state(self, state: State) -> None:
        own = self.net.state_dict()
        for k, v in state.items():
            if k not in own or tuple(own[k].shape) != tuple(v.shape):
                raise ValueError(f"unexpected parameter {k}")
        self.net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}, strict=False)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        return torch.sigmoid(self.net(torch.as_tensor(X, dtype=torch.float32))).numpy()

    def fit(self, X, y, *, epochs: int, part: Part, lr: float, batch_size: int,
            pos_weight: float, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        for name, p in self.net.named_parameters():
            p.requires_grad_(part == "all" or name.startswith(f"{part}."))
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
        Xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        self.net.train()
        for _ in range(epochs):
            order = torch.randperm(len(Xt), generator=g)
            for start in range(0, len(Xt), batch_size):
                idx = order[start:start + batch_size]
                opt.zero_grad()
                loss_fn(self.net(Xt[idx]), yt[idx]).backward()
                opt.step()
        for p in self.net.parameters():
            p.requires_grad_(True)

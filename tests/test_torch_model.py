import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flndr.fed.base import check_state_keys, encoder_part, head_part  # noqa: E402
from flndr.fed.reference import FedConfig, train_fedrep  # noqa: E402
from flndr.fed.torch_model import TorchMLP  # noqa: E402
from test_fed import _acc, _opposite_clients  # noqa: E402


def test_state_keys_split_cleanly():
    s = TorchMLP(13).get_state()
    check_state_keys(s)
    assert encoder_part(s) and head_part(s)


def test_head_only_fit_freezes_encoder():
    m = TorchMLP(3, hidden=(4,))
    before = m.get_state()
    rng = np.random.default_rng(0)
    m.fit(rng.normal(size=(64, 3)), rng.integers(0, 2, 64).astype(float), epochs=2,
          part="head", lr=0.01, batch_size=16, pos_weight=1.0, seed=0)
    after = m.get_state()
    assert all(np.array_equal(before[k], after[k]) for k in encoder_part(before))


def test_torch_fedrep_personalizes():
    clients = _opposite_clients()
    cfg = FedConfig(rounds=15, fedrep_head_epochs=3, lr=0.01, batch_size=32)
    res = train_fedrep(lambda s: TorchMLP(2, hidden=(8,), seed=s), clients, cfg)
    assert np.mean([_acc(res.models[c.client_id], c) for c in clients]) > 0.9

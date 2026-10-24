import numpy as np
import pytest

from flndr.fed.base import encoder_part, head_part, weighted_average
from flndr.fed.numpy_model import NumpyMLP
from flndr.fed.reference import ClientData, FedConfig, train_fedavg, train_fedrep, train_local


def test_numpy_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    m = NumpyMLP(4, hidden=(5, 3), seed=1)
    X, y = rng.normal(size=(16, 4)), (rng.random(16) < 0.3).astype(float)
    g = m._grads(X, y, pos_weight=2.0)
    for k in m.params:
        p = m.params[k]
        idx = tuple(rng.integers(0, s) for s in p.shape)
        old = p[idx]
        p[idx] = old + 1e-6
        up = m.loss(X, y, 2.0)
        p[idx] = old - 1e-6
        down = m.loss(X, y, 2.0)
        p[idx] = old
        assert abs((up - down) / 2e-6 - g[k][idx]) < 1e-5, k


def test_head_only_fit_leaves_encoder_untouched():
    rng = np.random.default_rng(0)
    m = NumpyMLP(3, hidden=(4,), seed=0)
    before = m.get_state()
    m.fit(rng.normal(size=(50, 3)), rng.integers(0, 2, 50), epochs=3, part="head", lr=0.01,
          batch_size=16, pos_weight=1.0, seed=0)
    after = m.get_state()
    for k in encoder_part(before):
        assert np.array_equal(before[k], after[k])
    assert any(not np.array_equal(before[k], after[k]) for k in head_part(before))


def test_weighted_average():
    a, b = {"encoder.w": np.array([0.0])}, {"encoder.w": np.array([3.0])}
    assert weighted_average([a, b], [1, 2])["encoder.w"][0] == 2.0
    with pytest.raises(ValueError):
        weighted_average([a, {"encoder.v": np.array([1.0])}], [1, 1])


def _opposite_clients(n=400):
    """Same input distribution, opposite labeling rule: only personalization fits both."""
    rng = np.random.default_rng(3)
    out = []
    for cid, sign in [("A", 1), ("B", -1)]:
        X = rng.normal(size=(n, 2))
        y = (sign * X[:, 0] > 0).astype(float)
        out.append(ClientData(cid, X, y))
    return out


def _acc(model, c):
    return float(((model.predict_proba(c.X) > 0.5) == c.y).mean())


CFG = FedConfig(rounds=15, fedavg_local_epochs=2, fedrep_head_epochs=3,
                fedrep_encoder_epochs=1, lr=0.01, batch_size=32, seed=0)


def make(seed):
    return NumpyMLP(2, hidden=(8,), seed=seed)


def test_fedrep_shares_only_encoder_and_keeps_heads():
    clients = _opposite_clients()
    res = train_fedrep(make, clients, CFG)
    for h in res.history:
        assert all(k.startswith("encoder.") for k in h["aggregated_keys"])
    a, b = res.models["A"].get_state(), res.models["B"].get_state()
    for k in encoder_part(a):
        assert np.array_equal(a[k], b[k]), "shared encoder must be identical"
    assert not np.allclose(a["head.W"], b["head.W"]), "heads must stay local"


def test_fedavg_is_global_and_fedrep_personalizes():
    clients = _opposite_clients()
    avg = train_fedavg(make, clients, CFG)
    a, b = avg.models["A"].get_state(), avg.models["B"].get_state()
    assert all(np.array_equal(a[k], b[k]) for k in a)
    rep = train_fedrep(make, clients, CFG)
    loc = train_local(make, clients, CFG)
    avg_acc = np.mean([_acc(avg.models[c.client_id], c) for c in clients])
    rep_acc = np.mean([_acc(rep.models[c.client_id], c) for c in clients])
    loc_acc = np.mean([_acc(loc.models[c.client_id], c) for c in clients])
    assert avg_acc < 0.7, "one global model cannot fit opposite rules"
    assert rep_acc > 0.9 and loc_acc > 0.9

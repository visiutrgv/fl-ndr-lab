import numpy as np
import pandas as pd
import pytest

from flndr.features import (FEATURE_COLUMNS, FeatureConfig, TrainOnlyScaler, build_windows,
                            check_no_forbidden_features)
from flndr.splits import PhasePlan, assign_phases, check_no_leakage
from flndr.zeek import normalize_conn

HOSTS = pd.DataFrame([{"host_ip": "10.0.0.1", "host_id": "h1", "org_id": "o1"}])


def _flows(rows):
    df = normalize_conn(pd.DataFrame(rows))
    df["flow_label"] = [r.get("label", "benign") for r in rows]
    df["episode_id"] = [r.get("ep") for r in rows]
    df["session_id"] = [r.get("sid") for r in rows]
    return df


def _row(ts, dur, out, dest="10.0.1.1", **kw):
    r = {"ts": ts, "uid": f"C{ts}", "id.orig_h": "10.0.0.1", "id.orig_p": 1,
         "id.resp_h": dest, "id.resp_p": 443, "duration": dur, "orig_bytes": out,
         "resp_bytes": 100, "conn_state": "SF", "missed_bytes": 0}
    r.update(kw)
    return r


def test_long_connection_lands_where_it_became_available():
    # Starts in window 0, ends in window 3: features must appear in window 3 only
    w = build_windows(_flows([_row(10, 950, 5e7)]), HOSTS, 0, 1200, FeatureConfig(window_s=300))
    assert w.loc[0, "log_out_bytes"] == 0
    assert w.loc[3, "log_out_bytes"] > 0


def test_features_never_use_the_future():
    cfg = FeatureConfig(window_s=60)
    early = [_row(10, 1, 1e6), _row(70, 1, 2e6, dest="10.0.1.2")]
    late = early + [_row(400, 1, 9e7, dest="10.0.1.3"), _row(500, 1, 5e5)]
    a = build_windows(_flows(early), HOSTS, 0, 600, cfg)
    b = build_windows(_flows(late), HOSTS, 0, 600, cfg)
    pd.testing.assert_frame_equal(a.loc[:5, FEATURE_COLUMNS], b.loc[:5, FEATURE_COLUMNS])


def test_novelty_and_idle_windows():
    w = build_windows(_flows([_row(10, 1, 1e3), _row(130, 1, 1e3)]), HOSTS, 0, 240,
                      FeatureConfig(window_s=60))
    assert w.loc[0, "novel_dests"] == 1 and w.loc[2, "novel_dests"] == 0
    assert w.loc[1, "label"] == "benign" and w.loc[1, "conn_count"] == 0


def test_window_labels():
    rows = [_row(10, 1, 1e3, label="malicious", ep="e1", sid="s1"),
            _row(70, 1, 1e3, label="uncertain", sid="s2"),
            _row(130, 1, 1e3, label="unattributed")]
    w = build_windows(_flows(rows), HOSTS, 0, 180, FeatureConfig(window_s=60))
    assert list(w["label"]) == ["malicious", "uncertain", "unknown"]
    assert w.loc[0, "episode_ids"] == "e1"


def test_forbidden_columns_rejected():
    check_no_forbidden_features(FEATURE_COLUMNS)
    with pytest.raises(ValueError):
        check_no_forbidden_features(FEATURE_COLUMNS + ["host_id"])


def test_scaler_uses_train_only():
    tr, te = np.zeros((10, 2)), np.full((5, 2), 100.0)
    s = TrainOnlyScaler(clip=8).fit(tr)
    assert np.all(s.transform(te) == 8.0)


def _windows(n=40, window_s=60.0):
    return pd.DataFrame({"org_id": "o1", "host_id": "h1",
                         "window_start": np.arange(n) * window_s,
                         "window_end": np.arange(1, n + 1) * window_s,
                         "label": "benign", "session_ids": "", "episode_ids": ""})


def test_phases_embargo_and_crossing_sessions():
    w = _windows()
    w.loc[19, "session_ids"] = "sX"
    w.loc[20, "session_ids"] = "sX"     # sX spans the train/validation boundary
    plan = PhasePlan({"train": (0, 1200), "validation": (1200, 2400)}, embargo_s=60)
    p = assign_phases(w, plan, run_start_ts=0)
    assert p.loc[19, "phase"] == "conflict" and p.loc[20, "phase"] == "conflict"
    assert p.loc[0, "phase"] == "embargo"
    assert p.attrs["crossing_sessions"] == ["sX"]
    check_no_leakage(p)


def test_leakage_check_catches_shared_episode():
    w = _windows()
    w["phase"] = ["train"] * 20 + ["test"] * 20
    w.loc[5, "episode_ids"] = "e1"
    w.loc[30, "episode_ids"] = "e1"
    with pytest.raises(AssertionError):
        check_no_leakage(w)


def test_phase_plan_rejects_overlap():
    with pytest.raises(ValueError):
        PhasePlan({"train": (0, 100), "validation": (50, 200)})

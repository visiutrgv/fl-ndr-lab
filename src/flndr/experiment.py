"""End to end experiment: verified flows to graded predictions, for every method.

Order of operations per organization (nothing later can influence anything earlier):

1. verify sessions, build causal windows, assign chronological phases, check leakage
2. fit the candidate detector on warm-up benign windows, then freeze it
3. classifier training rows = train phase candidates + seeded sample of quiet benign windows
4. fit the feature scaler on those training rows only
5. train every method (local, FedAvg, FedRep) on the same rows
6. score: candidate windows get the classifier score, all others ``-inf``
7. select each organization's threshold on its validation phase
8. grade the test phase once
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .detector import CandidateDetector, DetectorConfig, classifier_training_rows
from .features import FeatureConfig, TrainOnlyScaler, build_windows, feature_matrix
from .fed.reference import ClientData, FedConfig, train_fedavg, train_fedrep, train_local
from .manifest import SessionRecord
from .metrics import grade
from .splits import PhasePlan, assign_phases, check_no_leakage
from .thresholds import ThresholdResult, select_threshold
from .verify import VerifyConfig, verify
from .zeek import normalize_conn

METHODS = {"local": train_local, "fedavg": train_fedavg, "fedrep": train_fedrep}


@dataclass(frozen=True)
class ExperimentConfig:
    phases: PhasePlan
    features: FeatureConfig = FeatureConfig()
    detector: DetectorConfig = DetectorConfig()
    verify: VerifyConfig = VerifyConfig()
    fed: FedConfig = FedConfig()
    benign_sample_rate: float = 0.2
    recall_target: float = 0.9
    qualify_s: float = 0.0
    zeek_logging_delay_s: float = 0.0
    methods: tuple[str, ...] = ("local", "fedavg", "fedrep")
    model: str = "numpy"          # "numpy" or "torch"
    hidden: tuple[int, ...] = (64, 32)


@dataclass
class OrgInput:
    org_id: str
    records: list[SessionRecord]
    conn: pd.DataFrame
    storage_root: Path | None
    run_start_ts: float
    run_end_ts: float
    plan: dict | None = None


@dataclass
class OrgState:
    org_id: str
    ledger: pd.DataFrame
    windows: pd.DataFrame
    candidate: np.ndarray
    train_mask: np.ndarray
    scaler: TrainOnlyScaler
    X: np.ndarray                     # scaled features for every window
    episodes: pd.DataFrame
    reports: dict = field(default_factory=dict)


def prepare_org(o: OrgInput, cfg: ExperimentConfig) -> OrgState:
    ledger, flows = verify(o.records, normalize_conn(o.conn, cfg.zeek_logging_delay_s), o.storage_root,
                           o.plan, cfg.verify)
    hosts = (ledger.dropna(subset=["host_id"])
             .merge(pd.DataFrame([{"session_id": r.session_id, "host_ip": r.client_ip}
                                  for r in o.records]), on="session_id")
             [["host_ip", "host_id", "org_id"]].drop_duplicates())
    windows = build_windows(flows, hosts, o.run_start_ts, o.run_end_ts, cfg.features)
    windows = assign_phases(windows, cfg.phases, o.run_start_ts)
    check_no_leakage(windows)

    X_raw = feature_matrix(windows)
    labeled = windows["label"].isin(["benign", "malicious"]).to_numpy()
    warm = (windows["phase"] == "warmup").to_numpy() & (windows["label"] == "benign").to_numpy()
    if warm.sum() < 10:
        raise ValueError(f"{o.org_id}: only {warm.sum()} benign warm-up windows")
    det = CandidateDetector(cfg.detector).fit(X_raw[warm])
    candidate = det.is_candidate(X_raw)

    in_train = (windows["phase"] == "train").to_numpy()
    rows = classifier_training_rows(windows, candidate, cfg.benign_sample_rate, cfg.detector.seed)
    train_mask = rows & in_train & labeled
    scaler = TrainOnlyScaler().fit(X_raw[train_mask])

    verified_mal = ledger[(ledger["status"] == "verified") & (ledger["intended_label"] == "malicious")]
    episodes = (verified_mal.groupby("episode_id")
                .agg(start_ts=("start_ts", "min"), end_ts=("end_ts", "max")).reset_index())

    return OrgState(o.org_id, ledger, windows, candidate, train_mask, scaler,
                    scaler.transform(X_raw), episodes,
                    reports={"warmup_windows": int(warm.sum()),
                             "detector_cutoff": det.cutoff_,
                             "train_rows": int(train_mask.sum()),
                             "train_malicious": int((train_mask & (windows["label"] == "malicious")).sum()),
                             "crossing_sessions": windows.attrs.get("crossing_sessions", [])})


def _factory(cfg: ExperimentConfig, d_in: int):
    if cfg.model == "torch":
        from .fed.torch_model import TorchMLP
        return lambda seed: TorchMLP(d_in, cfg.hidden, seed)
    from .fed.numpy_model import NumpyMLP
    return lambda seed: NumpyMLP(d_in, cfg.hidden, seed)


def _phase_windows(st: OrgState, phase: str):
    m = (st.windows["phase"] == phase).to_numpy()
    return m, st.windows[m]


def run(orgs: list[OrgInput], cfg: ExperimentConfig) -> pd.DataFrame:
    """Return one row per (method, organization) with validation and test metrics."""
    states = [prepare_org(o, cfg) for o in orgs]
    clients = [ClientData(s.org_id, s.X[s.train_mask],
                          (s.windows["label"].to_numpy()[s.train_mask] == "malicious").astype(float))
               for s in states]
    make = _factory(cfg, states[0].X.shape[1])

    rows = []
    for method in cfg.methods:
        if method not in METHODS:
            raise ValueError(f"unknown method {method}")
        if method != "local" and len(states) < 2:
            continue
        models = METHODS[method](make, clients, cfg.fed).models
        for st in states:
            p = models[st.org_id].predict_proba(st.X)
            scores = np.where(st.candidate, p, -np.inf)

            vm, vw = _phase_windows(st, "validation")
            vlab = vw["label"].isin(["benign", "malicious"]).to_numpy()
            has_val_episodes = (vw[vlab]["episode_ids"].fillna("") != "").any()
            if has_val_episodes:
                thr = select_threshold(vw[vlab], scores[vm][vlab], cfg.recall_target)
            else:
                # No validation episodes for this org: no recall based threshold is
                # possible. Record it as infeasible and set a threshold that never
                # alerts, so the org is still graded and counted, not dropped.
                thr = ThresholdResult(float("inf"), False, cfg.recall_target, float("nan"), 0, 0)

            tm, tw = _phase_windows(st, "test")
            test_eps = st.episodes[st.episodes["episode_id"].isin(
                set(",".join(tw["episode_ids"]).split(",")) - {""})]
            g = grade(tw, scores[tm] >= thr.threshold, st.candidate[tm], test_eps,
                      cfg.features.window_s, cfg.qualify_s)
            rows.append({
                "method": method, "org_id": st.org_id,
                "threshold": thr.threshold, "threshold_feasible": thr.feasible,
                "val_episode_recall": thr.val_episode_recall, "val_episodes": thr.val_episodes,
                **{k: v for k, v in g.items() if k != "per_episode"},
                # Output only (no metric uses it): lets reports split recall by attack case
                "test_episodes": sorted(test_eps["episode_id"]),
                **{f"prep_{k}": v for k, v in st.reports.items() if k != "crossing_sessions"},
            })
    return pd.DataFrame(rows)

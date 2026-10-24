"""Whole pipeline on synthetic organizations. Checks wiring, not research results."""

from flndr.experiment import ExperimentConfig, OrgInput, run
from flndr.features import FeatureConfig
from flndr.fed.reference import FedConfig
from flndr.splits import PhasePlan
from synth import make_org

HOUR = 3600.0


def test_three_orgs_all_methods(tmp_path):
    orgs = []
    for i, (oid, has_backup) in enumerate([("org-a", True), ("org-b", True), ("org-c", False)]):
        root = tmp_path / oid
        recs, conn = make_org(oid, f"172.30.{i}.20", 0.0, 4 * HOUR, root, seed=10 + i,
                              exfil_count=24, exfil_after_s=HOUR, has_backup=has_backup)
        orgs.append(OrgInput(oid, recs, conn, root, 0.0, 4 * HOUR))
    cfg = ExperimentConfig(
        phases=PhasePlan({"warmup": (0, HOUR), "train": (HOUR, 2.5 * HOUR),
                          "validation": (2.5 * HOUR, 3.2 * HOUR), "test": (3.2 * HOUR, 4 * HOUR)},
                         embargo_s=60),
        features=FeatureConfig(window_s=60),
        fed=FedConfig(rounds=5, fedavg_local_epochs=2, fedrep_head_epochs=2, lr=0.005),
        hidden=(16, 8),
        recall_target=0.8,
    )
    res = run(orgs, cfg)
    assert set(res["method"]) == {"local", "fedavg", "fedrep"}
    assert len(res) == 9
    # Distinct exfiltration is far outside warm-up behavior, so the candidate stage
    # should pass every episode. Classifier recall is not asserted per org: with only
    # a handful of validation episodes the thresholds are unstable, which is the
    # episode count problem the protocol sizes the runs against.
    assert (res["candidate_recall"] == 1.0).all()
    assert (res["candidate_recall"] >= res["episode_recall"]).all()
    assert res["episode_recall"].mean() > 0.5
    assert res["threshold_feasible"].all()

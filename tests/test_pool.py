"""flndr.pool: pooling, paired counts and the exact statistics."""

import math

import pandas as pd

from flndr import pool as t


def _write(run_dir, rows):
    (run_dir / "report").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(run_dir / "report" / "results.csv", index=False)


def _row(method, org, episodes, undetected, fa, cand=1.0, feasible=True):
    return {
        "method": method, "org_id": org, "threshold_feasible": feasible,
        "host_days": 0.5, "false_alerts": fa, "false_alerts_per_host_day": fa / 0.5,
        "episodes": episodes, "episodes_detected": episodes - len(undetected),
        "episode_recall": (episodes - len(undetected)) / episodes,
        "candidate_recall": cand, "undetected_episodes": str(sorted(undetected)),
    }


def test_pool_and_pair(tmp_path):
    _write(tmp_path / "full-s1", [
        _row("local", "org-a", 10, ["e1", "e2"], 20),
        _row("fedavg", "org-a", 10, ["e2", "e3", "e4"], 30),
        _row("fedrep", "org-a", 10, ["e2"], 20),
    ])
    _write(tmp_path / "full-s2", [
        _row("local", "org-a", 10, [], 10),
        _row("fedavg", "org-a", 10, ["x1"], 12),
        _row("fedrep", "org-a", 10, [], 10),
    ])
    _write(tmp_path / "pilot-001", [_row("local", "org-a", 4, [], 1)])   # ignored

    df = t.load_runs(tmp_path)
    assert set(df["run_id"]) == {"full-s1", "full-s2"}

    p = t.pool(df).set_index(["variant", "org_id", "method"])
    r = p.loc[("full", "org-a", "fedavg")]
    assert (r["episodes"], r["detected"], r["false_alerts"]) == (20, 16, 42)
    assert math.isclose(r["sim_host_days"], 12.0)

    q = t.paired(df).set_index(["variant", "org_id", "method"])
    a = q.loc[("full", "org-a", "fedavg")]
    # s1: local missed e1,e2; fedavg missed e2,e3,e4 -> gained e1, lost e3,e4; s2: lost x1
    assert (a["gained"], a["lost"]) == (1, 3)
    assert a["delta_false_alerts"] == 12 and a["delta_fa_by_seed"] == "+10 +2"
    b = q.loc[("full", "org-a", "fedrep")]
    assert (b["gained"], b["lost"]) == (1, 0)

    s = t.status(tmp_path, df).set_index("run_id")["status"]
    assert s["full-s1"] == "graded" and s["late-s3"] == "pending"


def test_exact_statistics():
    lo, hi = t.clopper_pearson(10, 10)
    assert hi == 1.0 and math.isclose(lo, 0.6915, abs_tol=1e-4)      # protocol's 10/10 example
    lo, hi = t.clopper_pearson(30, 30)
    assert math.isclose(lo, 0.8843, abs_tol=1e-4)                    # protocol's 30/30 example
    lo, hi = t.poisson_ci(0)
    assert lo == 0.0 and math.isclose(hi, 3.6889, abs_tol=1e-4)
    assert t.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(t.mcnemar_exact(5, 0), 0.0625)


def test_main_tables_use_model_seed_0_and_sensitivity_has_all(tmp_path):
    _write(tmp_path / "full-s1", [
        _row("local", "org-a", 10, ["e1"], 20),
        _row("fedavg", "org-a", 10, ["e1", "e2"], 18),
        _row("fedrep", "org-a", 10, ["e1"], 19),
    ])
    d = tmp_path / "full-s1" / "report-m1"
    d.mkdir()
    pd.DataFrame([
        _row("local", "org-a", 10, [], 20),
        _row("fedavg", "org-a", 10, ["e3", "e4", "e5"], 25),
        _row("fedrep", "org-a", 10, [], 20),
    ]).to_csv(d / "results.csv", index=False)

    df_all = t.load_runs(tmp_path)
    assert sorted(df_all["model_seed"].unique()) == [0, 1]
    main = t.pool(df_all[df_all["model_seed"] == 0]).set_index(["variant", "org_id", "method"])
    assert main.loc[("full", "org-a", "fedavg"), "detected"] == 8        # model seed 0 only

    ms = t.model_seed_table(df_all).set_index(["variant", "org_id", "method", "model_seed"])
    assert (ms.loc[("full", "org-a", "fedavg", 0), "lost"], ms.loc[("full", "org-a", "fedavg", 1), "lost"]) == (1, 3)
    tex = t.tex_model_seeds(t.model_seed_table(df_all))
    assert "Model seed 1" in tex and "+0/$-$3" in tex

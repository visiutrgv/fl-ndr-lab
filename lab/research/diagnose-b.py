"""Diagnose why target org-b lost detection in the peer-observed test.

Reruns the peer-observed combination for target org-b (deployment seeds s1-s3, classifier
seeds 0-2) exactly as flndr.transfer does, but keeps every window's score instead of only
the graded totals. Writes nothing into runs/. A self-check regrades each method from the
kept scores and compares with the stored results.csv; a mismatch stops the script.

Questions it answers, per combination and method (local, fedavg, fedrep):

  1. Filter ceiling   How many validation and test attack episodes reach the classifier at
                      all (any candidate window)? Episodes that never do cannot be caught.
  2. Threshold basis  B never meets the 0.90 validation target. How many validation episodes
                      does the threshold rest on, and where does it sit among their scores?
  3. Ranking          Window-level AUC on test candidate windows (attack vs benign). If the
                      federated AUC is as high as local's, the model still separates attacks
                      from normal and the loss comes from where the threshold landed.
  4. Matched budget   DIAGNOSTIC ONLY (uses test labels): episodes caught if each method may
                      raise as many false alerts as local-only did. If federated models catch
                      as many as local at the same budget, the threshold, not the model, is
                      the problem.
  5. Score levels     Median test scores of benign and attack candidate windows.
  6. Recalibration    (--recalibrate) An alternative threshold rule that uses validation
                      data only: every method gets the lowest threshold whose validation
                      false alerts do not exceed what local-only raised on validation at its
                      protocol threshold. Graded on test as usual. Exploratory, run after
                      the locked analysis.

Usage, from the repository root on the lab VM:
    python lab/research/diagnose-b.py runs --out reports/generated/diagnose_b.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import flndr.experiment as E
from flndr.research import load_config, load_org, report_dirname, with_model_seed

TARGET, ORGS = "org-b", ["org-a", "org-b", "org-c"]


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC: chance a random attack window outscores a random benign one."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def episode_scores(win: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """Best score of any window holding the episode's flows (-inf if none is a candidate)."""
    ex = (pd.DataFrame({"ep": win["episode_ids"].fillna("").str.split(","), "s": scores})
          .explode("ep"))
    ex = ex[ex["ep"] != ""]
    return ex.groupby("ep")["s"].max()


def capture(states, cfg):
    """Same steps as flndr.experiment.run, but return the target's scores per method."""
    clients = [E.ClientData(s.org_id, s.X[s.train_mask],
                            (s.windows["label"].to_numpy()[s.train_mask] == "malicious").astype(float))
               for s in states]
    make = E._factory(cfg, states[0].X.shape[1])
    st = next(s for s in states if s.org_id == TARGET)
    out = {}
    for method in cfg.methods:
        models = E.METHODS[method](make, clients, cfg.fed).models
        p = models[TARGET].predict_proba(st.X)
        scores = np.where(st.candidate, p, -np.inf)
        vm, vw = E._phase_windows(st, "validation")
        vlab = vw["label"].isin(["benign", "malicious"]).to_numpy()
        thr = E.select_threshold(vw[vlab], scores[vm][vlab], cfg.recall_target)
        out[method] = (scores, thr)
    return st, out


def grade_at(st, scores, t, cfg):
    tm, tw = E._phase_windows(st, "test")
    test_eps = st.episodes[st.episodes["episode_id"].isin(
        set(",".join(tw["episode_ids"]).split(",")) - {""})]
    return E.grade(tw, scores[tm] >= t, st.candidate[tm], test_eps, cfg.features.window_s, cfg.qualify_s)


def matched_budget(st, scores, budget, cfg):
    """Most episodes caught with false alerts <= budget, scanning thresholds (test labels)."""
    tm, tw = E._phase_windows(st, "test")
    cand = np.unique(scores[tm][np.isfinite(scores[tm])])[::-1]
    best = (0, 0, float("inf"))
    lo, hi = 0, len(cand) - 1                      # false alerts rise as the threshold falls
    while lo <= hi:                                # find the lowest threshold within budget
        mid = (lo + hi) // 2
        g = grade_at(st, scores, cand[mid], cfg)
        if g["false_alerts"] <= budget:
            best = (g["episodes_detected"], g["false_alerts"], cand[mid]); lo = mid + 1
        else:
            hi = mid - 1
    return best


def val_false_alerts(vw, vscores, t):
    return int((vscores[(vw["label"] == "benign").to_numpy()] >= t).sum())


def recalibrated_threshold(vw, vscores, budget):
    """Lowest threshold whose validation false alerts stay within budget (validation only)."""
    ben = np.sort(vscores[(vw["label"] == "benign").to_numpy() & np.isfinite(vscores)])[::-1]
    if budget >= len(ben):
        fin = vscores[np.isfinite(vscores)]
        return float(fin.min()) if len(fin) else float("inf")
    # alerts fire at score >= t; allowing `budget` alerts means t just above the (budget+1)-th benign score
    return float(np.nextafter(ben[budget], np.inf))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--seeds", nargs="+", default=["s1", "s2", "s3"])
    ap.add_argument("--model-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    ap.add_argument("--out", type=Path, default=Path("reports/generated/diagnose_b.csv"))
    ap.add_argument("--recalibrate", action="store_true",
                    help="also grade the validation-only false alert budget threshold rule")
    a = ap.parse_args(argv)

    rows = []
    for seed in a.seeds:
        base = load_config(a.config)
        orgs = [load_org(a.runs_dir / (f"late-{seed}" if o == TARGET else f"full-{seed}"), o) for o in ORGS]
        print(f"\n### deployment seed {seed}: preparing organizations (once per seed)", flush=True)
        states = [E.prepare_org(o, base) for o in orgs]
        for ms in a.model_seeds:
            m = None if ms == 0 else ms
            cfg = with_model_seed(base, m)
            st, res = capture(states, cfg)
            stored = pd.read_csv(a.runs_dir / f"transfer-b-{seed}" / report_dirname(m) / "results.csv")
            vm, vw = E._phase_windows(st, "validation")
            tm, tw = E._phase_windows(st, "test")
            lab_t = tw["label"].to_numpy()
            local_fa = None
            local_val_fa = None
            for method in ["local", "fedavg", "fedrep"]:
                scores, thr = res[method]
                g = grade_at(st, scores, thr.threshold, cfg)
                ref = stored[(stored.org_id == TARGET) & (stored.method == method)].iloc[0]
                if (g["episodes_detected"], g["false_alerts"]) != (int(ref.episodes_detected), int(ref.false_alerts)):
                    print(f"SELF-CHECK FAILED {seed} m{ms} {method}: kept scores give "
                          f"{g['episodes_detected']}/{g['false_alerts']}, stored "
                          f"{ref.episodes_detected}/{ref.false_alerts}", file=sys.stderr)
                    return 1
                vsc = scores[vm]
                if method == "local":
                    local_fa = g["false_alerts"]
                    local_val_fa = val_false_alerts(vw, vsc, thr.threshold)
                ve = episode_scores(vw, scores[vm])
                te = episode_scores(tw, scores[tm])
                st_t = scores[tm]
                fin = np.isfinite(st_t)
                atk = st_t[fin & (lab_t == "malicious")]
                ben = st_t[fin & (lab_t == "benign")]
                vreach = np.isfinite(ve.to_numpy())
                mb = matched_budget(st, scores, local_fa, cfg)
                rows.append({
                    "seed": seed, "model_seed": ms, "method": method,
                    "val_episodes": len(ve), "val_reachable": int(vreach.sum()),
                    "val_caught_at_thr": int((ve >= thr.threshold).sum()),
                    "threshold": round(float(thr.threshold), 4), "feasible": bool(thr.feasible),
                    "val_reachable_scores": " ".join(f"{x:.3f}" for x in sorted(ve[vreach], reverse=True)),
                    "test_episodes": len(te), "test_reachable": int(np.isfinite(te.to_numpy()).sum()),
                    "caught": g["episodes_detected"], "false_alerts": g["false_alerts"],
                    "auc_windows": round(auc(atk, ben), 3),
                    "median_attack": round(float(np.median(atk)), 3) if len(atk) else float("nan"),
                    "median_benign": round(float(np.median(ben)), 3) if len(ben) else float("nan"),
                    "budget": local_fa, "caught_at_budget": mb[0], "fa_at_budget": mb[1],
                })
                if a.recalibrate:
                    rt = recalibrated_threshold(vw, vsc, local_val_fa)
                    rg = grade_at(st, scores, rt, cfg)
                    rows[-1].update({"val_fa_budget": local_val_fa, "recal_threshold": round(rt, 4),
                                     "recal_val_fa": val_false_alerts(vw, vsc, rt),
                                     "recal_caught": rg["episodes_detected"],
                                     "recal_false_alerts": rg["false_alerts"]})
            df = pd.DataFrame(rows)
            cur = df[(df.seed == seed) & (df.model_seed == ms)]
            print(f"\n=== target org-b, seed {seed}, classifier seed {ms} (self-check passed) ===")
            print(cur[["method", "val_reachable", "val_episodes", "threshold", "val_reachable_scores",
                       "test_reachable", "test_episodes", "caught", "false_alerts", "auc_windows",
                       "median_attack", "median_benign", "caught_at_budget", "fa_at_budget"]
                      + (["val_fa_budget", "recal_threshold", "recal_caught", "recal_false_alerts"]
                         if a.recalibrate else [])]
                  .to_string(index=False), flush=True)

    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("\n### SUMMARY (paste this back)")
    print(df.drop(columns=["val_reachable_scores"]).to_csv(index=False))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

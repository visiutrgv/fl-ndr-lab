"""Draw every results figure for the final report and the slides.

Reads the pooled tables that `python -m flndr.pool runs --out reports/generated`
writes, and saves PNGs to reports/figures/.

    python reports/make_figures.py            # from the repository root

Needs matplotlib (`pip install -e '.[figures]'`).

Figures
  everyone-knows.png   full variant, all orgs (slides: Findings pt. 1)
  no-one-knows.png     late variant, all orgs (slides: Findings pt. 2)
  main-test-bars.png   peer-observed test, all orgs (slides: Findings pt. 3)
  company-b.png        org B in all three variants (report Fig. 2, slides: Findings pt. 4)
  b-three-seeds.png    org B, peer-observed, classifier seeds 0-2 (report Fig. 3, slides: Findings pt. 5)
  main-test.png        peer-observed test with 95% intervals (report Fig. 1, slides: backup)
  b-diagnostic.png     org B: attacks caught at each method's own threshold vs at local-only's
                       false alert budget (report Fig. 4), from results/diagnose_b.csv

All bar values are totals over the three deployment seeds under classifier seed 0,
except b-three-seeds.png, which shows each classifier seed separately.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
GEN, OUT = ROOT / "generated", ROOT / "figures"

METHODS = ["local", "fedavg", "fedrep"]
MNAME = {"local": "Alone", "fedavg": "Shared model", "fedrep": "Shared + personal part"}
MCOL = {"local": "#8A8F99", "fedavg": "#0072B2", "fedrep": "#E69F00"}   # Okabe-Ito blue and orange
ORGS = ["org-a", "org-b", "org-c"]
ONAME = {"org-a": "Company A", "org-b": "Company B", "org-c": "Company C"}
INK, GREY = "#14213D", "#555B66"
W = 0.27

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 20,
    "axes.titlesize": 24, "axes.labelsize": 20, "xtick.labelsize": 20, "ytick.labelsize": 18,
    "legend.fontsize": 20, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "savefig.facecolor": "white",
})


def _legend(fig, marker=False):
    if marker:
        h = [Line2D([], [], marker="o", ls="", ms=11, color=MCOL[m], label=MNAME[m]) for m in METHODS]
    else:
        h = [Patch(color=MCOL[m], label=MNAME[m]) for m in METHODS]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               frameon=False, handlelength=1.2, columnspacing=2.0)


def _labels(ax, bars, texts, ymax):
    for b, t in zip(bars, texts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ymax * 0.015, t,
                ha="center", va="bottom", fontsize=18, color=INK)


def _finish(fig, note, name):
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=18, color=GREY, linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=3)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def situation(p, variant, name):
    d = p[p.variant == variant].set_index(["org_id", "method"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.0))
    x = np.arange(3)
    for i, m in enumerate(METHODS):
        fa = [int(d.loc[(o, m), "false_alerts"]) for o in ORGS]
        rc = [100 * d.loc[(o, m), "recall"] for o in ORGS]
        _labels(a1, a1.bar(x + (i - 1) * W, fa, W * .92, color=MCOL[m]), [str(v) for v in fa], 150)
        _labels(a2, a2.bar(x + (i - 1) * W, rc, W * .92, color=MCOL[m]), [f"{v:.0f}" for v in rc], 100)
    a1.set_ylim(0, 150); a2.set_ylim(0, 112); a2.set_yticks([0, 25, 50, 75, 100])
    a1.set_title("False alarms (fewer is better)", pad=14)
    a2.set_title("Attacks caught, % (more is better)", pad=14)
    for ax in (a1, a2):
        ax.set_xticks(x, [ONAME[o] for o in ORGS]); ax.tick_params(axis="x", length=0)
    _legend(fig)
    n = {o: int(d.loc[(o, "local"), "episodes"]) for o in ORGS}
    _finish(fig, f"Totals over three full lab runs. Attacks per company: A {n['org-a']}, "
                 f"B {n['org-b']}, C {n['org-c']}.", name)


def company_b(p):
    b = p[p.org_id == "org-b"].set_index(["variant", "method"])
    sit = [("full", "Everyone\nknows it"), ("late", "No one\nknows it"), ("transfer", "Peers know it\n(main test)")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.0))
    x = np.arange(3)
    for i, m in enumerate(METHODS):
        fa = [int(b.loc[(v, m), "false_alerts"]) for v, _ in sit]
        dt = [int(b.loc[(v, m), "detected"]) for v, _ in sit]
        _labels(a1, a1.bar(x + (i - 1) * W, fa, W * .92, color=MCOL[m]), [str(v) for v in fa], 110)
        _labels(a2, a2.bar(x + (i - 1) * W, dt, W * .92, color=MCOL[m]), [str(v) for v in dt], 50)
    a1.set_ylim(0, 110); a2.set_ylim(0, 50)
    a1.set_title("False alarms (fewer is better)", pad=14)
    a2.set_title("Attacks caught (more is better)", pad=14)
    for ax in (a1, a2):
        ax.set_xticks(x, [s for _, s in sit]); ax.tick_params(axis="x", length=0)
    _legend(fig)
    nb = {v: int(b.loc[(v, "local"), "episodes"]) for v, _ in sit}
    _finish(fig, "Company B only, totals over three full lab runs. \"It\" is the backup service.\n"
                 f"Attacks: {nb['full']} when everyone knows it, {nb['late']} in the other two situations.",
            "company-b.png")


def main_test_ci(p):
    d = p[p.variant == "transfer"].set_index(["org_id", "method"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.0))
    x = np.arange(3)
    for i, m in enumerate(METHODS):
        xs = x + (i - 1) * 0.22
        fa = np.array([d.loc[(o, m), "false_alerts"] for o in ORGS], float)
        hd = np.array([d.loc[(o, m), "sim_host_days"] for o in ORGS], float)
        lo = np.array([d.loc[(o, m), "fa_lo"] for o in ORGS]) * hd
        hi = np.array([d.loc[(o, m), "fa_hi"] for o in ORGS]) * hd
        a1.errorbar(xs, fa, yerr=[fa - lo, hi - fa], fmt="o", ms=11, color=MCOL[m], elinewidth=2, capsize=4)
        rc = np.array([100 * d.loc[(o, m), "recall"] for o in ORGS])
        rl = np.array([100 * d.loc[(o, m), "recall_lo"] for o in ORGS])
        rh = np.array([100 * d.loc[(o, m), "recall_hi"] for o in ORGS])
        a2.errorbar(xs, rc, yerr=[rc - rl, rh - rc], fmt="o", ms=11, color=MCOL[m], elinewidth=2, capsize=4)
    a1.set_ylim(0, 160); a2.set_ylim(0, 105); a2.set_yticks([0, 25, 50, 75, 100])
    a1.set_title("False alarms (fewer is better)", pad=14)
    a2.set_title("Attacks caught, % (more is better)", pad=14)
    for ax in (a1, a2):
        ax.set_xticks(x, [ONAME[o] for o in ORGS]); ax.tick_params(axis="x", length=0); ax.set_xlim(-.6, 2.6)
    _legend(fig, marker=True)
    n = {o: int(d.loc[(o, "local"), "episodes"]) for o in ORGS}
    _finish(fig, "Main test, totals over three full lab runs. Bars show 95% confidence intervals.\n"
                 f"Attacks per company: A {n['org-a']}, B {n['org-b']}, C {n['org-c']}.", "main-test.png")


def b_three_seeds(ms):
    b = ms[(ms.variant == "transfer") & (ms.org_id == "org-b")].set_index(["model_seed", "method"])
    seeds = sorted(b.index.get_level_values(0).unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.0))
    x = np.arange(len(seeds))
    for i, m in enumerate(METHODS):
        fa = [int(b.loc[(s, m), "false_alerts"]) for s in seeds]
        dt = [int(b.loc[(s, m), "detected"]) for s in seeds]
        _labels(a1, a1.bar(x + (i - 1) * W, fa, W * .92, color=MCOL[m]), [str(v) for v in fa], 140)
        _labels(a2, a2.bar(x + (i - 1) * W, dt, W * .92, color=MCOL[m]), [str(v) for v in dt], 70)
    a1.set_ylim(0, 140); a2.set_ylim(0, 70)
    a1.set_title("False alarms (fewer is better)", pad=14)
    a2.set_title("Attacks caught (more is better)", pad=14)
    for ax in (a1, a2):
        ax.set_xticks(x, [f"Try {s + 1}" for s in seeds]); ax.tick_params(axis="x", length=0)
    _legend(fig)
    n = int(b.loc[(seeds[0], "local"), "episodes"])
    _finish(fig, f"Company B, main test, totals over three full lab runs, {n} attacks.\n"
                 "Each try retrains the models on the same traffic from a different random start.",
            "b-three-seeds.png")


def b_diagnostic(d, n_graded):
    seeds = sorted(d.model_seed.unique())
    g = d.groupby(["model_seed", "method"])[["caught", "caught_at_budget", "test_episodes"]].sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 6.0), sharey=True)
    x = np.arange(len(seeds))
    for i, m in enumerate(METHODS):
        own = [int(g.loc[(s, m), "caught"]) for s in seeds]
        bud = [int(g.loc[(s, m), "caught_at_budget"]) for s in seeds]
        _labels(a1, a1.bar(x + (i - 1) * W, own, W * .92, color=MCOL[m]), [str(v) for v in own], 70)
        _labels(a2, a2.bar(x + (i - 1) * W, bud, W * .92, color=MCOL[m]), [str(v) for v in bud], 70)
    a1.set_ylim(0, 70)
    a1.set_title("At each method's own threshold", pad=14)
    a2.set_title("At Alone's false alarm count", pad=14)
    a1.set_ylabel("Attacks caught")
    for ax in (a1, a2):
        ax.set_xticks(x, [f"Try {s + 1}" for s in seeds]); ax.tick_params(axis="x", length=0)
    _legend(fig)
    _finish(fig, f"Company B, main test, totals over three full lab runs, {n_graded} attacks.\n"
                 "Right: diagnostic that lets every method raise as many false alarms as Alone (uses test labels).",
            "b-diagnostic.png")


def main():
    OUT.mkdir(exist_ok=True)
    p = pd.read_csv(GEN / "pooled.csv")
    situation(p, "full", "everyone-knows.png")
    situation(p, "late", "no-one-knows.png")
    situation(p, "transfer", "main-test-bars.png")
    company_b(p)
    main_test_ci(p)
    diag = ROOT.parent / "results" / "diagnose_b.csv"
    if diag.exists():
        pb = p[(p.variant == "transfer") & (p.org_id == "org-b") & (p.method == "local")]
        b_diagnostic(pd.read_csv(diag), int(pb["episodes"].iloc[0]))
    ms_path = GEN / "model_seeds.csv"
    if ms_path.exists():
        b_three_seeds(pd.read_csv(ms_path))
    else:
        print("skipped b-three-seeds.png: no", ms_path)


if __name__ == "__main__":
    main()

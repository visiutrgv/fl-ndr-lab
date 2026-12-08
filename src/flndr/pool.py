"""Pool graded deployments across seeds and write the paper's result tables.

    python -m flndr.pool runs --out reports/generated

Reads every ``runs/<variant>-s<N>/report/results.csv`` (variant is ``full`` or
``late``) and every ``runs/transfer-<t>-s<N>`` from flndr.transfer (target org rows
only; variant ``transfer``). The pilot and anything else is ignored. Writes:

- ``per_seed.csv``   one row per deployment, org and method (copied fields)
- ``pooled.csv``     per variant, org and method, pooled over graded seeds
- ``paired.csv``     each federated method against local only, paired by episode
- ``status.csv``     which of the six planned deployments are graded
- ``per_case_pooled.csv``  transfer targets, recall per attack case (H3)
- ``tab-status.tex``, ``tab-pooled.tex``, ``tab-paired.tex``, ``tab-cases.tex``,
  ``macros.tex``
                     LaTeX the report includes, so it updates when a seed lands

Statistics follow docs/protocol.md: uncertainty comes from episodes, never windows.

- Episode recall: pooled detected / pooled episodes, exact Clopper-Pearson 95%.
- False alerts: pooled count over pooled monitored *simulated* host-days (protocol
  section 5; 1 simulated day = 7200 s), exact Poisson 95%.
- Paired change vs local: the same test episodes are graded under both methods, so
  episodes gained and lost are counted directly from ``undetected_episodes`` and
  tested with an exact two-sided McNemar (binomial) test.

Pure standard library math for the intervals and tests, so this runs anywhere the
analysis venv does.
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PLANNED = [f"{v}-s{s}" for v in ("full", "late") for s in (1, 2, 3)]
RUN_RE = re.compile(r"^(full|late)-s(\d+)$")
TRANSFER_RE = re.compile(r"^transfer-([abc])-s(\d+)$")
REPORT_RE = re.compile(r"^report(?:-m(\d+))?$")   # report/ is model seed 0
METHODS = ["local", "fedavg", "fedrep"]
METHOD_TEX = {"local": "Local", "fedavg": "FedAvg", "fedrep": "FedRep"}
VARIANTS = ["full", "late", "transfer"]
VARIANT_TEX = {"full": "Full", "late": "Late", "transfer": "Peer obs."}
CASES = ["distinct", "overlapping", "matched"]
ALPHA = 0.05
# Protocol section 5: "host day" means a simulated host day. flndr.metrics divides by
# real host days, so rates are rescaled here by real_day / simulated_day.
SIM_DAY_S = 7200.0


# ---------------------------------------------------------------- exact statistics

def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    """Root of a monotone f on [lo, hi] (f(lo) and f(hi) have opposite signs)."""
    flo = f(lo)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == (flo > 0):
            lo, flo = mid, f(mid)
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    lo = 0.0 if k == 0 else _bisect(lambda p: (1 - _binom_cdf(k - 1, n, p)) - alpha / 2, 0.0, 1.0)
    hi = 1.0 if k == n else _bisect(lambda p: _binom_cdf(k, n, p) - alpha / 2, 0.0, 1.0)
    return (lo, hi)


def _pois_cdf(k: int, mu: float) -> float:
    if k < 0:
        return 0.0
    term, total = math.exp(-mu), math.exp(-mu)
    for i in range(1, k + 1):
        term *= mu / i
        total += term
    return total


def poisson_ci(k: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson count."""
    top = max(10.0, 5.0 * (k + 10))
    lo = 0.0 if k == 0 else _bisect(lambda m: (1 - _pois_cdf(k - 1, m)) - alpha / 2, 1e-12, top)
    hi = _bisect(lambda m: _pois_cdf(k, m) - alpha / 2, 1e-12, top)
    return (lo, hi)


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p value from the discordant pair counts."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2.0 * _binom_cdf(k, n, 0.5))


# ---------------------------------------------------------------- loading

def _episodes(cell) -> set[str]:
    if isinstance(cell, (list, tuple, set)):
        return set(cell)
    if cell is None or (isinstance(cell, float) and math.isnan(cell)) or str(cell).strip() in ("", "[]"):
        return set()
    return set(ast.literal_eval(str(cell)))


def load_runs(runs_dir: Path, sim_day_s: float = SIM_DAY_S) -> pd.DataFrame:
    """Graded deployments plus transfer combinations (target org rows only).

    Every model seed is loaded (``report/`` is model seed 0, ``report-m<N>/`` is N);
    the main tables use model seed 0 only, see ``main``.
    """
    frames = []
    for csv in sorted(runs_dir.glob("*/report*/results.csv")):
        rm = REPORT_RE.match(csv.parent.name)
        if not rm:
            continue
        model_seed = int(rm.group(1) or 0)
        run_id = csv.parent.parent.name
        m, mt = RUN_RE.match(run_id), TRANSFER_RE.match(run_id)
        if m:
            variant, seed = m.group(1), int(m.group(2))
            d = pd.read_csv(csv)
        elif mt:
            variant, seed = "transfer", int(mt.group(2))
            d = pd.read_csv(csv)
            d = d[d["org_id"] == f"org-{mt.group(1)}"]   # peers are context, not graded here
        else:
            continue
        d.insert(0, "model_seed", model_seed)
        d.insert(0, "seed", seed)
        d.insert(0, "variant", variant)
        d.insert(0, "run_id", run_id)
        frames.append(d)
    if not frames:
        raise SystemExit(f"no graded deployments (runs/<full|late>-sN/report/results.csv) under {runs_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["undetected_set"] = df["undetected_episodes"].map(_episodes)
    df["candidate_hits"] = (df["candidate_recall"] * df["episodes"]).round().astype(int)
    df["threshold_feasible"] = df["threshold_feasible"].astype(str).str.lower().eq("true")
    df["sim_host_days"] = df["host_days"] * 86400.0 / sim_day_s
    return df


def load_cases(runs_dir: Path) -> pd.DataFrame:
    frames = []
    for csv in sorted(runs_dir.glob("transfer-*/report/per_case.csv")):
        mt = TRANSFER_RE.match(csv.parent.parent.name)
        if mt:
            d = pd.read_csv(csv)
            d.insert(0, "seed", int(mt.group(2)))
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pool_cases(c: pd.DataFrame) -> pd.DataFrame:
    if c.empty:
        return c
    rows = []
    for (org, case, method), g in c.groupby(["org_id", "attack_case", "method"]):
        n, k = int(g["episodes"].sum()), int(g["detected"].sum())
        lo, hi = clopper_pearson(k, n)
        rows.append({"org_id": org, "attack_case": case, "method": method,
                     "seeds": ",".join(f"s{s}" for s in sorted(g["seed"])),
                     "episodes": n, "detected": k, "recall": k / n if n else math.nan,
                     "recall_lo": lo, "recall_hi": hi})
    out = pd.DataFrame(rows)
    out["attack_case"] = pd.Categorical(out["attack_case"], CASES, ordered=True)
    out["method"] = pd.Categorical(out["method"], METHODS, ordered=True)
    return out.sort_values(["org_id", "attack_case", "method"]).reset_index(drop=True)


# ---------------------------------------------------------------- pooling

def pool(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, org, method), g in df.groupby(["variant", "org_id", "method"], sort=True):
        n, k = int(g["episodes"].sum()), int(g["episodes_detected"].sum())
        fa, hd = int(g["false_alerts"].sum()), float(g["sim_host_days"].sum())
        r_lo, r_hi = clopper_pearson(k, n)
        f_lo, f_hi = poisson_ci(fa)
        rows.append({
            "variant": variant, "org_id": org, "method": method,
            "seeds": ",".join(f"s{s}" for s in sorted(g["seed"])), "n_seeds": len(g),
            "episodes": n, "detected": k,
            "recall": k / n if n else math.nan, "recall_lo": r_lo, "recall_hi": r_hi,
            "candidate_hits": int(g["candidate_hits"].sum()),
            "candidate_recall": int(g["candidate_hits"].sum()) / n if n else math.nan,
            "false_alerts": fa, "sim_host_days": hd,
            "fa_per_host_day": fa / hd if hd else math.nan,
            "fa_lo": f_lo / hd if hd else math.nan, "fa_hi": f_hi / hd if hd else math.nan,
            "seeds_threshold_feasible": int(g["threshold_feasible"].sum()),
        })
    out = pd.DataFrame(rows)
    out["method"] = pd.Categorical(out["method"], METHODS, ordered=True)
    out["variant"] = pd.Categorical(out["variant"], VARIANTS, ordered=True)
    return out.sort_values(["variant", "org_id", "method"]).reset_index(drop=True)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    key = ["variant", "seed", "org_id"]
    local = df[df["method"] == "local"].set_index(key)
    for method in ("fedavg", "fedrep"):
        fed = df[df["method"] == method].set_index(key)
        both = local.add_suffix("_l").join(fed.add_suffix("_f"), how="inner")  # same columns on both sides
        for (variant, org), g in both.groupby(level=["variant", "org_id"], sort=True):
            gained = lost = n = 0
            fa_l = fa_f = 0
            per_seed_dfa = []
            for _, r in g.iterrows():
                if r["episodes_l"] != r["episodes_f"]:
                    raise ValueError(f"{variant} {org}: local and {method} graded different episode counts")
                gained += len(r["undetected_set_l"] - r["undetected_set_f"])
                lost += len(r["undetected_set_f"] - r["undetected_set_l"])
                n += int(r["episodes_l"])
                fa_l += int(r["false_alerts_l"])
                fa_f += int(r["false_alerts_f"])
                per_seed_dfa.append(int(r["false_alerts_f"]) - int(r["false_alerts_l"]))
            hd = float(g["sim_host_days_l"].sum())
            rows.append({
                "variant": variant, "org_id": org, "method": method,
                "seeds": ",".join(f"s{s}" for s in sorted(g.index.get_level_values("seed"))),
                "episodes": n, "gained": gained, "lost": lost,
                "delta_recall": (gained - lost) / n if n else math.nan,
                "mcnemar_p": mcnemar_exact(gained, lost),
                "false_alerts_local": fa_l, "false_alerts_fed": fa_f,
                "delta_false_alerts": fa_f - fa_l,
                "delta_fa_per_host_day": (fa_f - fa_l) / hd if hd else math.nan,
                "fa_ratio": fa_f / fa_l if fa_l else math.nan,
                "delta_fa_by_seed": " ".join(f"{d:+d}" for d in per_seed_dfa),
            })
    out = pd.DataFrame(rows)
    out["variant"] = pd.Categorical(out["variant"], VARIANTS, ordered=True)
    return out.sort_values(["variant", "org_id", "method"]).reset_index(drop=True)


def status(runs_dir: Path, df: pd.DataFrame) -> pd.DataFrame:
    graded = set(df["run_id"])
    rows = []
    for run_id in PLANNED:
        d = runs_dir / run_id
        if run_id in graded:
            st = "graded"
        elif (d / "report.failed.txt").exists() or (d / "report.txt").exists():
            st = "report failed"
        elif d.exists():
            st = "running or incomplete"
        else:
            st = "pending"
        rows.append({"run_id": run_id, "status": st})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LaTeX

def _pct(x: float) -> str:
    return "--" if x != x else f"{x:.2f}"


def _signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def _org(o: str) -> str:
    return o.replace("org-", "").upper()


def tex_pooled(p: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{|l|l|l|c|c|c|c|}",
        r"\hline",
        r"\textbf{Variant} & \textbf{Org} & \textbf{Method} & \textbf{Seeds} & "
        r"\textbf{Episode recall [95\% CI] (det./ep.)} & \textbf{FA per sim. host-day [95\% CI] (count)} & "
        r"\textbf{Cand. recall} \\",
        r"\hline",
    ]
    for (variant, org), g in p.groupby(["variant", "org_id"], sort=True, observed=True):
        for _, r in g.iterrows():
            feas = "" if r["seeds_threshold_feasible"] == r["n_seeds"] else r"$^\dagger$"
            lines.append(
                f"{VARIANT_TEX[variant]} & {_org(org)} & {METHOD_TEX[r['method']]}{feas} & {r['n_seeds']} & "
                f"{_pct(r['recall'])} [{_pct(r['recall_lo'])}, {_pct(r['recall_hi'])}] ({r['detected']}/{r['episodes']}) & "
                f"{r['fa_per_host_day']:.1f} [{r['fa_lo']:.1f}, {r['fa_hi']:.1f}] ({r['false_alerts']}) & "
                f"{_pct(r['candidate_recall'])} \\\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def tex_paired(q: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{|l|l|l|c|c|c|c|c|}",
        r"\hline",
        r"\textbf{Variant} & \textbf{Org} & \textbf{Method} & \textbf{Episodes} & "
        r"\textbf{Gained / lost} & \textbf{$\Delta$ recall (McNemar $p$)} & "
        r"\textbf{False alerts local $\rightarrow$ fed.} & \textbf{$\Delta$ FA by seed} \\",
        r"\hline",
    ]
    for (variant, org), g in q.groupby(["variant", "org_id"], sort=True, observed=True):
        for _, r in g.iterrows():
            lines.append(
                f"{VARIANT_TEX[variant]} & {_org(org)} & {METHOD_TEX[r['method']]} & {r['episodes']} & "
                f"+{r['gained']} / $-${r['lost']} & {_signed(r['delta_recall'])} ({r['mcnemar_p']:.3f}) & "
                f"{r['false_alerts_local']} $\\rightarrow$ {r['false_alerts_fed']} & "
                f"{r['delta_fa_by_seed'].replace('-', '$-$')} \\\\"
            )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def tex_cases(pc: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{|l|l|c|c|c|}", r"\hline",
             r"\textbf{Target} & \textbf{Attack case} & \textbf{Local} & \textbf{FedAvg} & \textbf{FedRep} \\",
             r"\hline"]
    if pc.empty:
        lines += [r"\multicolumn{5}{|c|}{no transfer combinations graded yet} \\", r"\hline",
                  r"\end{tabular}"]
        return "\n".join(lines) + "\n"
    for org, g in pc.groupby("org_id", sort=True):
        for case, gc in g.groupby("attack_case", sort=True, observed=True):
            cells = []
            for m in METHODS:
                r = gc[gc["method"] == m]
                cells.append("--" if r.empty else
                             f"{int(r['detected'].iloc[0])}/{int(r['episodes'].iloc[0])} ({_pct(float(r['recall'].iloc[0]))})")
            lines.append(f"{_org(org)} & {case} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def model_seed_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per variant, org, method and model seed: pooled counts and the paired change
    against local-only, over the deployment seeds graded for that model seed."""
    rows = []
    for ms, d in df.groupby("model_seed", sort=True):
        p = pool(d).set_index(["variant", "org_id", "method"])
        q = paired(d).set_index(["variant", "org_id", "method"])
        for key, r in p.iterrows():
            row = {"variant": key[0], "org_id": key[1], "method": key[2], "model_seed": int(ms),
                   "seeds": r["seeds"], "detected": int(r["detected"]), "episodes": int(r["episodes"]),
                   "false_alerts": int(r["false_alerts"])}
            if key in q.index:
                qr = q.loc[key]
                row.update(gained=int(qr["gained"]), lost=int(qr["lost"]), mcnemar_p=float(qr["mcnemar_p"]),
                           delta_false_alerts=int(qr["delta_false_alerts"]))
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["variant"] = pd.Categorical(out["variant"], VARIANTS, ordered=True)
    out["method"] = pd.Categorical(out["method"], METHODS, ordered=True)
    return out.sort_values(["variant", "org_id", "method", "model_seed"]).reset_index(drop=True)


def tex_model_seeds(t: pd.DataFrame) -> str:
    """Federated methods only: paired change vs local-only under each model seed."""
    seeds = sorted(t["model_seed"].unique()) if not t.empty else [0]
    head = " & ".join(f"\\textbf{{Model seed {m}}}" for m in seeds)
    lines = [r"\begin{tabular}{|l|l|l|" + "c|" * len(seeds) + "}", r"\hline",
             r"\textbf{Variant} & \textbf{Org} & \textbf{Method} & " + head + r" \\", r"\hline"]
    fed = t[t["method"] != "local"] if not t.empty else t
    for (variant, org), g in fed.groupby(["variant", "org_id"], sort=True, observed=True):
        for method, gm in g.groupby("method", sort=True, observed=True):
            cells = []
            for m in seeds:
                r = gm[gm["model_seed"] == m]
                if r.empty or pd.isna(r["gained"].iloc[0]):
                    cells.append("--")
                    continue
                r = r.iloc[0]
                cells.append(f"+{int(r['gained'])}/$-${int(r['lost'])}, "
                             f"FA {_signed_int(int(r['delta_false_alerts']))} ({r['mcnemar_p']:.3f})")
            lines.append(f"{VARIANT_TEX[variant]} & {_org(org)} & {METHOD_TEX[method]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def _signed_int(x: int) -> str:
    return f"{x:+d}".replace("-", "$-$")


def tex_status(s: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{|l|l|}", r"\hline",
             r"\textbf{Deployment} & \textbf{Status} \\", r"\hline"]
    for _, r in s.iterrows():
        v, seed = r["run_id"].split("-")
        lines.append(f"{v.capitalize()} {seed.upper()} & {r['status']} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def tex_ms_macro(ms: pd.DataFrame) -> str:
    seeds = sorted(ms["model_seed"].unique()) if not ms.empty else [0]
    return f"\\newcommand{{\\ModelSeedCount}}{{{len(seeds)}}}\n"


def tex_macros(df: pd.DataFrame, s: pd.DataFrame) -> str:
    graded = s[s["status"] == "graded"]["run_id"].tolist()
    transfer = sorted(set(df.loc[df["variant"] == "transfer", "run_id"]))
    full = [r for r in graded if r.startswith("full")]
    late = [r for r in graded if r.startswith("late")]
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    m = {
        "GradedCount": str(len(graded)),
        "FullSeedCount": str(len(full)),
        "LateSeedCount": str(len(late)),
        "TransferCount": str(len(transfer)),
        "GradedList": ", ".join(r.replace("-", " ").upper() for r in graded),
        "ResultsGenerated": when,
    }
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flndr.pool", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/generated"))
    ap.add_argument("--sim-day-s", type=float, default=SIM_DAY_S,
                    help="seconds per simulated day (protocol: 7200)")
    a = ap.parse_args(argv)

    df_all = load_runs(a.runs_dir, a.sim_day_s)
    df = df_all[df_all["model_seed"] == 0].copy()      # main analysis: configured model seed
    p, q, s = pool(df), paired(df), status(a.runs_dir, df)
    ms = model_seed_table(df_all)
    pc = pool_cases(load_cases(a.runs_dir))

    a.out.mkdir(parents=True, exist_ok=True)
    keep = [c for c in df.columns if c not in ("undetected_set",)]
    df[keep].to_csv(a.out / "per_seed.csv", index=False)
    p.to_csv(a.out / "pooled.csv", index=False)
    q.to_csv(a.out / "paired.csv", index=False)
    s.to_csv(a.out / "status.csv", index=False)
    (a.out / "tab-pooled.tex").write_text(tex_pooled(p))
    (a.out / "tab-paired.tex").write_text(tex_paired(q))
    (a.out / "tab-status.tex").write_text(tex_status(s))
    (a.out / "tab-cases.tex").write_text(tex_cases(pc))
    pc.to_csv(a.out / "per_case_pooled.csv", index=False)
    (a.out / "macros.tex").write_text(tex_macros(df, s) + tex_ms_macro(ms))
    ms.to_csv(a.out / "model_seeds.csv", index=False)
    (a.out / "tab-modelseeds.tex").write_text(tex_model_seeds(ms))

    pd.set_option("display.width", 220)
    print(s.to_string(index=False), "\n")
    cols = ["variant", "org_id", "method", "seeds", "detected", "episodes", "recall",
            "recall_lo", "recall_hi", "false_alerts", "fa_per_host_day", "candidate_recall"]
    print(p[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"), "\n")
    cols = ["variant", "org_id", "method", "episodes", "gained", "lost", "mcnemar_p",
            "false_alerts_local", "false_alerts_fed", "delta_fa_by_seed"]
    print(q[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not pc.empty:
        print("\n" + pc.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if ms["model_seed"].nunique() > 1:
        cols = ["variant", "org_id", "method", "model_seed", "seeds", "detected", "episodes",
                "false_alerts", "gained", "lost", "mcnemar_p"]
        print("\nModel seeds:\n" + ms[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWrote {a.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

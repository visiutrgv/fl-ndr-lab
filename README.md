# FL-NDR: Benefits and Risks of Benign-Behavior Transfer in Federated Network Detection

Damian Villarreal, Andres Gonzales, Ruby Gonzalez, Luis Tapia (UTRGV)

When one organization starts using a new legitimate service (here, a cloud backup), its network detector raises false alerts. If peer organizations already know that service, federated learning could teach the target that it is benign. The risk: exfiltration that reuses the same service may stop raising alerts too.

This repository holds everything for the study: the traffic lab, the labeling and grading pipeline, the federated classifiers, the analysis, the graded results, the reports and the class demo.

**Main finding:** the largest reductions in false alerts came with missed attacks. At the weakest organization (B), personalized federation (FedRep) became quieter and less sensitive in two of three classifier seeds, losing 12 and 15 attack episodes (exact McNemar p = 0.003 and 0.019). The strong organizations (A, C) were barely affected. A diagnostic (`lab/research/diagnose-b.py`) shows why: federation ranked B's attacks better, but B's alert threshold rested on only three or four validation attacks, and the better scores pushed it higher. See `reports/final-report.tex`.

## Repository layout

| Path | What it holds |
|---|---|
| `src/flndr/` | Python package: Zeek parsing, session verification, features, candidate detector, classifiers, federation, thresholds, grading, pooling |
| `configs/` | Experiment settings: `research.yaml` (the study), `research-smoke.yaml` (quick check), `pilot.yaml` (Milestone 1 pilot) |
| `lab/pilot/` | Traffic lab: Docker services (WebDAV storage over TLS, web server), client image, certificates |
| `lab/research/` | Lab compose file and organization profiles, and the scripts that run, grade, diagnose and publish the deployments |
| `lab/demo/` | `demo.sh`, the live class demo |
| `tests/` | `pytest` suite |
| `docs/` | `protocol.md` (locked protocol), `research-runbook.md` and `pilot-runbook.md` (operations), `flower-adapter.md` |
| `webapp/` | Live progress page used during the runs |
| `.github/workflows/` | Runs the test suite on every push and pull request |
| `results/` | Graded result tables (CSV only) and the target B diagnostic (`diagnose_b.csv`) |
| `reports/` | `milestone1.tex`, `milestone2.tex`, `final-report.tex`, generated tables (`generated/`), figures (`figures/`, drawn by `make_figures.py`), earlier drafts (`archive/`) |

Raw packet captures, Zeek logs and storage receipts are not in git (about 60 GB per deployment). They stay on the lab VM under `runs/`.

## Key modules in `src/flndr/`

| Module | Role |
|---|---|
| `zeek.py`, `verify.py`, `manifest.py` | Read Zeek conn logs and the session manifest; label each session verified, attempted, failed or uncertain from client status, server SHA-256 receipts and Zeek flows |
| `features.py`, `splits.py` | Five-minute host windows, causal timing, chronological phases with a leakage check |
| `detector.py` | Isolation forest candidate detector, fitted on warm-up and frozen |
| `fed/` | MLP (64, 32, 1) in PyTorch, with a NumPy reference: local-only, FedAvg (whole model averaged), FedRep (encoder averaged, head kept local) |
| `thresholds.py`, `metrics.py` | Per-organization threshold on validation for a 0.90 episode recall target; episode-level grading |
| `experiment.py`, `research.py` | One deployment: prepare each organization, train the three methods, grade; `--model-seed` for classifier seed repeats |
| `scenarios.py`, `pilot.py` | Session schedules for the lab clients; the single-organization pilot from Milestone 1 |
| `transfer.py` | Peer-observed test: target from a `late` deployment, peers from the matching `full` deployment, with a built-in local-row check |
| `pool.py` | Pool deployment seeds, exact Clopper-Pearson and Garwood intervals, exact McNemar on paired episodes, classifier seed table, LaTeX tables |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[torch,dev,figures]'
pytest -q
```

## Reproducing the study

1. **Run the six deployments** (`full` and `late`, deployment seeds s1 to s3, about 16 hours each). See `docs/research-runbook.md` and `lab/research/run-all.sh`.
2. **Peer-observed test** for each target and seed:
   ```bash
   python -m flndr.transfer runs --seeds s1 s2 s3 --targets org-a org-b org-c --config configs/research.yaml
   ```
3. **Classifier seeds 1 and 2** for every condition:
   ```bash
   ./lab/research/model-seeds.sh --runs "full-s1 full-s2 full-s3 late-s1 late-s2 late-s3" --transfer "s1 s2 s3"
   ```
4. **Pool, tables and figures:**
   ```bash
   python -m flndr.pool runs --out reports/generated
   python reports/make_figures.py
   ```
5. **Report:** `reports/final-report.tex` is a single file with the tables inlined; upload it with `reports/figures/` to Overleaf, or `latexmk -pdf final-report.tex` in `reports/`.

To regrade from the CSVs in `results/` without the raw captures, point the pooling step at that folder: `python -m flndr.pool results --out reports/generated`.

## Class demo

On the lab VM, from the repository root:

```bash
bash lab/demo/demo.sh --rehearse   # once beforehand; saves a backup of the output
bash lab/demo/demo.sh              # live, pauses between steps
bash lab/demo/demo.sh --replay     # no compute, shows the saved run
```

It reruns one peer-observed combination (target B, deployment seed s1, classifier seed 1), prints each step as it happens, and checks that the rerun matches the original result exactly. The original result is backed up and restored, so the demo never changes the study's results.

## Protocol

Locked on 2026-10-24 before the test period was opened: hypotheses H1 to H6, recall tolerance 0.05, three deployment seeds by three classifier seeds, at least 30 episodes per organization per attack case where possible, false alerts per simulated host-day (one simulated day is 7200 s). H5 and H6 are left to future work.

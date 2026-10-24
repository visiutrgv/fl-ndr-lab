# fl-ndr-lab

Code and lab definitions for **Benefits and Risks of Benign Behavior Transfer in Federated Network Detection** (Villarreal, Gonzales, Gonzalez, Tapia, UTRGV).

Question: when does sharing knowledge of benign network behavior across organizations reduce local false alerts, and when does it also hide similar attacks?

## Layout

```
lab/pilot/          Milestone 1 stack: rclone WebDAV over TLS, content service, client, tcpdump
  profiles/         workload profiles (seeded) that expand into reviewable plans
configs/            analysis configs (phases, window size, detector, training)
src/flndr/
  scenarios.py      plan and run sessions, write the execution manifest (client side)
  manifest.py       validated manifest records
  zeek.py           Zeek JSON logs, feature availability time
  verify.py         observed labels from client, server and network evidence
  features.py       causal host window features
  splits.py         chronological phases, leakage checks
  detector.py       frozen IsolationForest candidate stage
  thresholds.py     per org threshold for the recall target
  metrics.py        false alerts per host day, recall, candidate recall, precision, delay
  experiment.py     the whole pipeline for every method
  pilot.py          Milestone 1 report for one run folder
  fed/              local, FedAvg, FedRep reference; NumPy and PyTorch models
docs/
  protocol.md       decisions to lock before collecting research data
  pilot-runbook.md  step by step Milestone 1, every command explained
  flower-adapter.md spec and acceptance test for the Flower deployment
tests/              leakage, verifier, causality, threshold, federation, end to end tests
```

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Then follow `docs/pilot-runbook.md`.

## Important info

- No lab data in git: captures, manifests, storage, feature tables and models live under `runs/` (gitignored)
- Labels come from `flndr.verify`, never from a detector
- Identifiers, labels and scenario fields never enter `FEATURE_COLUMNS` (`features.check_no_forbidden_features`)
- Thresholds and hyperparameters are chosen on validation. Test is opened once
- Every change to `docs/protocol.md` after data collection starts goes in its change log

## Status

| Piece | State |
|---|---|
| Pilot stack, cert script, scenario runner | Written. Runner dry run tested; stack not yet run on the lab VM |
| Verifier, features, splits, detector, thresholds, metrics | Written and unit tested on synthetic fixtures |
| Federation reference (local, FedAvg, FedRep) with NumPy model | Written and tested, including encoder only aggregation |
| PyTorch model | Written; its tests skip until `pip install -e '.[torch]'` |
| Flower adapter | Spec only (`docs/flower-adapter.md`) |
| 3 org Proxmox topology | Not started |

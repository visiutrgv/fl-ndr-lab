# Experiment protocol (draft)

- **Status:** **locked Oct 24, 2026.** Every decision in section 4 uses its proposed default. Changes from here on go in the change log with a date and reason, and never after looking at test results
- **Source documents:** the approved proposal ("Benefits and Risks of Benign Behavior Transfer in Federated Network Detection") and `NDR_Lab_Architecture_Draft.md` (Sept 24, 2026)
- **Rule:** nothing here may be changed after looking at test results

## 1. Research question

Under what conditions does transferring benign network behavior across organizations reduce false alerts without degrading attack detection?

## 2. Hypotheses and the comparison that tests each

| ID | Hypothesis | Comparison | Primary metric |
|---|---|---|---|
| H1 | FedRep lowers target false alerts on a benign service that peers know and the target does not | FedRep vs local only, target org, peer observed condition | False alerts per host day at the common recall target |
| H2 | H1 holds without losing more recall than the tolerance | Same as H1 | End to end episode recall, difference vs local only |
| H3 | The recall cost grows as exfiltration resembles the benign service | Same, split by attack case: distinct, overlapping, matched | Recall per attack case |
| H4 | Personalization limits negative transfer | FedRep vs FedAvg, all orgs, worst org | Per org change vs local only |
| H5 | The benefit comes from the relevant behavior, not from more data | Peer sessions of the service vs equal volume of other benign sessions (paired runs) | Difference in false alerts |
| H6 | Federation adds value beyond a small local label budget | FedRep vs local head adaptation with k labeled sessions, k in the label budget set | False alerts at the recall target |

## 3. Activity conditions (from the proposal)

- **Locally familiar:** the service is in the target's own train and validation data
- **Peer observed:** absent from the target's train and validation, present in selected peers' train data
- **Unseen in the federation:** absent from every organization's train and validation

Each condition needs its own benign service type: backup, file sync, and a third service held out from everyone (proposed: a bulk download plus upload "media sync" workflow with a different schedule shape).

## 4. Decisions to lock

| Item | Locked value | Status |
|---|---|---|
| Alert unit | 5 minute host window (pilot uses 60 s) | Locked |
| Recall target | 0.90 episode recall | Locked |
| Recall loss tolerance | 0.05 absolute vs local only | Locked |
| Qualifying alert window | Decision time no later than episode end + 1 window | Locked |
| Label budget set for H6 | 0, 5, 10, 20 independent sessions | Locked |
| Candidate detector | IsolationForest, 200 trees, cutoff at the 0.90 warm up quantile, frozen | Locked |
| Benign sample rate for classifier training | 0.2 of quiet benign windows, same seed rule for every method | Locked |
| Feature scaling | Fixed log transforms, then a per org scaler fit on that org's training rows | Locked |
| Feature list | The 13 columns in `flndr.features.FEATURE_COLUMNS` | Locked |
| Time compression | 1 simulated day = 2 real hours | Locked |
| Phase lengths (simulated days) | warm up 1, train 3, validation 1, adaptation 1, test 2 | Locked |
| Embargo | 1 window after each boundary | Locked |
| Aggregation weights | Local training rows | Locked |
| Training budget | FedAvg rounds × local epochs = local only epochs. FedRep: 5 head epochs + 1 encoder epoch per round | Locked |
| Model | MLP, input → 64 → 32 → 1, Adam, class weighted BCE | Locked |
| Seeds | 3 deployment seeds × 3 model seeds | Locked |
| Empirical map axes | Peer coverage 0/1/2 peers, attack case distinct/overlapping/matched, workload difference low/high | Locked |

## 5. Data generation and budget

- Organizations generate traffic independently (no east to west traffic). So **peer coverage, paired runs and attack similarity are chosen at data selection time**, not by separate lab runs
- Separate lab runs are needed only for:
  - **Two variants per org:** "full" (the service runs throughout) and "late" (the service appears only in the test phase). For a given target, use its late variant and the peers' full variants
  - **Independent deployment seeds**
- Budget: 2 variants × 3 seeds = 6 lab runs, all orgs in parallel. At 8 simulated days and 2 h per day, each run takes about 16 h, so about 100 h of generation in total
- Layout (decided Oct 24): one VM, each organization on its own Docker network with its own capture, 3 hosts per organization. Shared storage and content services sit on every org network but never route between them
- Attack episodes: **at least 30 independent episodes per org per attack case in the test phase, pooled over the 3 deployment seeds** (10 per seed). Reason: 10 of 10 detected still gives a 95% Clopper Pearson lower bound near 0.69; 30 of 30 gives about 0.88. The research profiles schedule 12 per attack case per host across train to test, which puts about 10 per case per org in each test phase
- With time compression, "host day" means a simulated host day. State this in every table

## 6. Labels

- The intended label comes from the scenario plan. The observed label comes only from `flndr.verify` evidence: client exit status, server side SHA-256 receipt, and Zeek flows joined by endpoints and time
- Session states: verified, attempted, failed, uncertain, missing. Only verified sessions produce training or grading labels. Every other state is counted in the run report
- Window states: malicious, benign, uncertain, unknown. Unattributed flows make a window unknown; they are never assumed benign
- Manual audit: a stratified sample of 20 windows per label per run, plus every uncertain join

## 7. Splits and leakage

- Chronological phases with common boundaries across orgs: warm up, train, validation, adaptation, test
- Sessions that cross a boundary are removed from both sides (`splits.assign_phases`)
- `splits.check_no_leakage` runs on every experiment and fails it if a session or episode is in two phases
- Hyperparameters and thresholds are chosen on validation only. Test is opened **once**, after the protocol is frozen and all arms are configured
- Adaptation phase labels (H6) are never taken from the test phase

## 8. Methods

| Method | What is shared | Notes |
|---|---|---|
| Detector alone | nothing | Candidate cutoff only, no classifier |
| Local only | nothing | Same rows and budget as the federated arms |
| Local head adaptation | nothing | k labeled sessions from the adaptation phase |
| FedAvg | whole model | Global baseline |
| FedRep | encoder only | Heads persist locally; ablation of personalization is FedRep vs FedAvg |

The in process implementation in `flndr.fed.reference` is the reference. The Flower deployment must reproduce it (`docs/flower-adapter.md`).

## 9. Metrics

Defined in `flndr.metrics`: false alerts per host day, end to end episode recall (including candidate misses), candidate recall, precision, detection delay (from feature availability time), per org change vs local only, worst org. Uncertainty from deployment seeds and episode level resampling, never from windows.

## 10. Shadow mode (proposal commitment)

Minimal version, pending advisor confirmation: replay the frozen pipeline over the held out telemetry in time order, one window at a time, using only data available at each decision time. Log a recommendation per window and change nothing. Report agreement with the batch evaluation and the distribution of decision delay.

## 11. Out of scope

Policy learning, cold start clients with no labels, formal privacy guarantees (differential privacy, secure aggregation), claims about commercial NDR products, federated alert grouping.

## 12. Human subjects

All traffic is generated by lab scripts from synthetic files on isolated networks. No student or range traffic is collected. Confirm with the advisor that no IRB review is needed on that basis, and keep this lab off the range networks so it stays true.

## Change log

- 2026-10-24: first draft
- 2026-10-24: all section 4 items locked at their defaults. One VM layout with per org networks and captures. Episode count pooled over deployment seeds

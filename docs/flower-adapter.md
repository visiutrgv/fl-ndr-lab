# Flower adapter: spec

Not built yet. Owner: model and federation workstream. This is the spec the adapter has to meet.

## Why the reference exists first

`flndr.fed.reference` runs local, FedAvg and FedRep in one process. Its tests prove that FedRep only ever averages `encoder.*` keys and that heads stay local. The Flower version adds orchestration across VMs; it must not change the math.

## Requirements

- **Same model interface.** The ClientApp wraps a `base.Model` (`TorchMLP` for research runs)
- **FedRep messages carry encoder keys only.** The server never receives or sends `head.*` arrays. Assert this in the server strategy, not only in the client
- **Persistent client state.** Each client keeps its head weights between rounds in Flower's per node context state (see Flower's stateful clients guide). Optimizer state is recreated per fit call, matching the reference, unless the protocol changes that
- **Same seeds and schedule.** Per round: head epochs with the encoder frozen, then encoder epochs with the head frozen, using the same seed formula as `train_fedrep`
- **Same aggregation weights.** Weighted by local training rows when `weight_by_samples` is true
- **Data never leaves the client.** Clients load their own feature table from local disk; the server gets arrays and row counts only

## Acceptance test

Run the same three org synthetic fixture (`tests/test_end_to_end.py`) through Flower simulation and through the reference with identical seeds and float64 or deterministic torch settings:

- Encoder weights after each round match within 1e-6
- Final per org scores match within 1e-6
- A deliberately broken client that sends a `head.*` key makes the round fail

Pin the Flower version in `pyproject.toml` once this passes, and record it in every run config.

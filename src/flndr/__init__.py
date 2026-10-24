"""Benign behavior transfer in federated network detection.

Modules, in pipeline order:

- ``scenarios``  plan and run lab sessions, write the execution manifest (runs in the client container)
- ``manifest``   typed manifest records and loading (analysis side)
- ``zeek``       read Zeek JSON logs
- ``verify``     reconcile manifest, server receipt and Zeek flows into observed labels
- ``features``   causal host window features, keyed on when data was actually available
- ``splits``     chronological phases and leakage checks
- ``detector``   frozen local candidate generator (IsolationForest)
- ``thresholds`` per organization alert threshold for a recall target
- ``metrics``    false alerts per host day, episode recall, candidate recall, precision, delay
- ``fed``        local, FedAvg and FedRep training with interchangeable models
"""

__version__ = "0.1.0"

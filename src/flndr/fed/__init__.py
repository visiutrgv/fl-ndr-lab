"""Local, FedAvg and FedRep training.

``reference`` runs all three in one process with any model that follows
``base.Model``. It is the ground truth for the federation logic: the Flower
deployment must reproduce its results for the same seeds (see docs/flower-adapter.md).
"""

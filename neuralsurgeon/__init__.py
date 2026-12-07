"""NeuralSurgeon: a flight recorder and diagnostician for neural network training.

    from neuralsurgeon import inspect

    with inspect(model, optimizer=opt):
        train(model, dataset)
"""

from . import analysis, surgery
from .analysis import Finding, analyze, detector
from .recorder import NonFiniteError, Session, StopTraining, current, inspect, log, step
from .diff import DiffReport, diff
from .store import Run, list_runs
from .timetravel import BisectResult, Replay, VerifyResult
from .experiment import ExperimentResult, experiment

__version__ = "0.1.0"


def open(path: str) -> Run:  # noqa: A001 - mirrors the CLI verb
    """Open a recorded run for querying."""
    return Run(path)


__all__ = [
    "inspect",
    "log",
    "step",
    "current",
    "open",
    "analyze",
    "detector",
    "Finding",
    "Run",
    "Session",
    "NonFiniteError",
    "list_runs",
    "analysis",
    "diff",
    "DiffReport",
    "Replay",
    "experiment",
    "ExperimentResult",
    "StopTraining",
    "surgery",
]

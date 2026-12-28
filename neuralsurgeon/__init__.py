"""NeuralSurgeon: a flight recorder and diagnostician for neural network training.

from neuralsurgeon import inspect

with inspect(model, optimizer=opt):
    train(model, dataset)
"""

from . import analysis, surgery, tune
from .analysis import Finding, analyze, detector
from .diff import DiffReport, diff
from .experiment import ExperimentResult, experiment
from .recorder import NonFiniteError, Session, StopTraining, current, inspect, log, log_labels, step
from .snapshots import SnapshotReport, check_snapshots
from .store import Run, UnsupportedFormatError, list_runs
from .timetravel import BisectResult, Replay, ReplayMismatchError, VerifyResult

__version__ = "0.1.0.dev0"


def open(path: str) -> Run:
    """Open a recorded run for querying."""
    return Run(path)


__all__ = [
    "inspect",
    "log",
    "log_labels",
    "step",
    "current",
    "open",
    "analyze",
    "detector",
    "Finding",
    "Run",
    "Session",
    "NonFiniteError",
    "UnsupportedFormatError",
    "list_runs",
    "analysis",
    "diff",
    "DiffReport",
    "Replay",
    "BisectResult",
    "VerifyResult",
    "ReplayMismatchError",
    "experiment",
    "ExperimentResult",
    "StopTraining",
    "check_snapshots",
    "SnapshotReport",
    "surgery",
    "tune",
]

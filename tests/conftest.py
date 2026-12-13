import pytest
import torch


@pytest.fixture
def runs(tmp_path):
    return tmp_path / "runs"


@pytest.fixture(autouse=True)
def _tune_on_cpu(monkeypatch):
    """Fine-tuning tests build their inputs on the CPU; on a Mac or a CUDA
    machine ``lora`` would otherwise train on the GPU by default. Tests for a
    GPU pass ``device=`` explicitly (see test_mps.py)."""
    import sys

    import neuralsurgeon.tune  # noqa: F401  (the package's `lora` name is the function; patch the module)

    monkeypatch.setattr(sys.modules["neuralsurgeon.tune.lora"], "default_device", lambda: torch.device("cpu"))

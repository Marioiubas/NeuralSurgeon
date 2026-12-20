"""Pre-flight memory check and the low-memory watchdog (no network, CPU only)."""

from __future__ import annotations

import subprocess
import types

import pytest

import neuralsurgeon as ns
from neuralsurgeon.tune import memcheck

pytest.importorskip("peft")
pytest.importorskip("transformers")

from test_tune import _tiny_model
from test_tune_lora import _rows

GiB = 1 << 30


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALSURGEON_HOME", str(tmp_path / "home"))


@pytest.fixture
def model_dir(tmp_path):
    return _tiny_model(tmp_path / "m", n_embd=64, n_layer=2, n_head=4)


def _ram(monkeypatch, avail, total=16 * GiB):
    monkeypatch.setattr(memcheck, "system_memory", lambda: (avail, total))


def test_checkpoint_params_match_the_model(model_dir):
    counts = memcheck.checkpoint_params(model_dir)
    assert counts is not None
    base = ns.tune.load_base(model_dir)
    # tied embeddings are stored once, as in the model
    assert sum(counts.values()) == base.info.n_params
    assert base.load_check["checked"] is True


def test_checkpoint_params_from_local_cache_when_hub_unreachable(model_dir, monkeypatch):
    """Offline, a hub id is resolved through the local cache snapshot (Campaign III: the
    load check silently did not run with HF_HUB_OFFLINE=1)."""
    import huggingface_hub

    def no_hub(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", no_hub)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(model_dir))
    assert memcheck.checkpoint_params("org/model", "rev") == memcheck.checkpoint_params(model_dir)

    def not_cached(*a, **k):
        raise FileNotFoundError("not in cache")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", not_cached)
    assert memcheck.checkpoint_params("org/model", "rev") is None


def test_load_refused_when_weights_do_not_fit(model_dir, monkeypatch):
    _ram(monkeypatch, 1000)
    with pytest.raises(ns.tune.InsufficientMemoryError, match="weights need"):
        ns.tune.load_base(model_dir)
    with pytest.warns(ResourceWarning):
        ns.tune.load_base(model_dir, memory_check="warn", register=False)
    base = ns.tune.load_base(model_dir, memory_check="off", register=False)
    assert base.load_check == {"checked": False}
    with pytest.raises(ValueError):
        ns.tune.load_base(model_dir, memory_check="maybe")


def test_lora_refused_before_any_run_is_created(model_dir, tmp_path, monkeypatch):
    base = ns.tune.load_base(model_dir)
    monkeypatch.setattr(memcheck, "device_memory", lambda d: (10 * 1024 * 1024, 16 * GiB))
    runs = tmp_path / "runs"
    with pytest.raises(ns.tune.InsufficientMemoryError) as e:
        ns.tune.lora(base, _rows(64), runs_dir=runs, max_steps=3, batch_size=8, max_length=32)
    assert "Lower batch_size" in str(e.value)
    assert e.value.estimate.total > e.value.estimate.budget
    assert not runs.exists() or not any(runs.iterdir())


def test_estimate_scales_with_batch_and_length(model_dir):
    from peft import LoraConfig, get_peft_model

    base = ns.tune.load_base(model_dir)
    model = get_peft_model(base.model, LoraConfig(r=4, target_modules=["c_attn"], task_type="CAUSAL_LM"))
    small = memcheck.estimate_training(model, batch_size=2, seq_len=16, device="cpu")
    big = memcheck.estimate_training(model, batch_size=8, seq_len=16, device="cpu")
    assert big.activations == 4 * small.activations
    assert big.adapter == small.adapter > 0
    assert small.optimizer == 2 * small.adapter  # float32 adapter, two Adam moments
    d = small.to_dict()
    assert d["total"] == small.total and "activations" in small.format()


def test_attention_probability_rule():
    cfg = types.SimpleNamespace
    assert memcheck.keeps_attention_probs(cfg(_attn_implementation="eager", attn_pdrop=0.0))
    assert memcheck.keeps_attention_probs(cfg(_attn_implementation="sdpa", attention_dropout=0.1))
    assert not memcheck.keeps_attention_probs(cfg(_attn_implementation="sdpa", attention_dropout=0.0))


def test_watchdog_stops_training_cleanly(model_dir, tmp_path, monkeypatch):
    base = ns.tune.load_base(model_dir)
    calls = {"n": 0}

    def ram():
        calls["n"] += 1
        return (8 * GiB if calls["n"] < 4 else 100 * 1024 * 1024), 16 * GiB

    monkeypatch.setattr(memcheck, "system_memory", ram)
    res = ns.tune.lora(base, _rows(64), runs_dir=tmp_path / "runs", max_steps=20, batch_size=4, max_length=32)
    assert res.stopped_reason and "safety floor" in res.stopped_reason
    assert 0 < res.steps < 20
    assert not res.ok
    assert (res.adapter_dir / "adapter_config.json").exists()
    assert res.memory["min_available"] == 100 * 1024 * 1024
    assert "STOPPED EARLY" in ns.tune.format_result(res)
    rec = ns.tune.adapters.get(res.adapter_id)
    assert rec["ok"] is False
    with pytest.raises(ns.tune.AdapterBlockedError):
        ns.tune.adapters.load(res.adapter_id)


def test_out_of_memory_error_stops_training(model_dir, tmp_path, monkeypatch):
    base = ns.tune.load_base(model_dir)
    model = base.model
    orig = type(model).forward
    calls = {"n": 0}

    def forward(self, *a, **k):
        calls["n"] += self.training
        if self.training and calls["n"] == 3:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)")
        return orig(self, *a, **k)

    monkeypatch.setattr(type(model), "forward", forward)
    res = ns.tune.lora(base, _rows(64), runs_dir=tmp_path / "runs", max_steps=10, batch_size=4, max_length=32)
    assert res.stopped_reason and "out of memory" in res.stopped_reason
    assert res.steps == 2 and not res.ok


def test_other_runtime_errors_still_raise(model_dir, tmp_path, monkeypatch):
    base = ns.tune.load_base(model_dir)

    def forward(self, *a, **k):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(type(base.model), "forward", forward)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ns.tune.lora(base, _rows(32), runs_dir=tmp_path / "runs", max_steps=3, batch_size=4, max_length=32)


def test_mac_vm_stat_parsing(monkeypatch):
    vm_stat = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               10000.\n"
        "Pages active:                            500000.\n"
        "Pages inactive:                           20000.\n"
        "Pages speculative:                         3000.\n"
        "Pages purgeable:                           1000.\n"
    )

    def run(cmd, **k):
        out = str(16 * GiB) if cmd[0] == "sysctl" else vm_stat
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(memcheck.subprocess, "run", run)
    avail, total = memcheck._mac_memory()
    assert total == 16 * GiB
    assert avail == (10000 + 20000 + 3000 + 1000) * 16384


def test_watchdog_floor_and_bad_fraction(monkeypatch):
    _ram(monkeypatch, 4 * GiB, 64 * GiB)
    wd = memcheck.Watchdog("cpu")
    assert wd.floor == int(0.05 * 64 * GiB)
    assert wd.check() is None
    assert memcheck.Watchdog("cpu", floor="2GB").floor > 0
    assert memcheck.Watchdog("cpu", enabled=False).check() is None
    with pytest.raises(ValueError):
        memcheck.resolve_fraction(1.5)

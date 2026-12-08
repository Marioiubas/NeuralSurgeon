"""Adapter registry and lineage (T5): register, version, load, export, resume, lineage."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

import neuralsurgeon as ns

pytest.importorskip("peft")
pytest.importorskip("transformers")

from test_tune import _tiny_model
from test_tune_lora import _rows

from neuralsurgeon.tune import adapters


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALSURGEON_HOME", str(tmp_path / "home"))


@pytest.fixture
def model_dir(tmp_path):
    return _tiny_model(tmp_path / "m", n_embd=64, n_layer=2, n_head=4)


def _train(model_dir, tmp_path, **kw):
    kw.setdefault("max_steps", 6)
    return ns.tune.lora(
        ns.tune.load_base(model_dir), kw.pop("data", _rows(80)), runs_dir=tmp_path / "runs", verbose=False, **kw
    )


def _x(base):
    return base.tokenizer(["w1 w2 w3 w4"], return_tensors="pt")


def test_lora_registers_versions_and_reloads(model_dir, tmp_path):
    r1 = _train(model_dir, tmp_path, name="support-bot")
    r2 = _train(model_dir, tmp_path, name="support-bot", lr=1e-3)
    assert r1.adapter_id.startswith("ad_") and r1.adapter_id != r2.adapter_id
    assert (r1.version, r2.version) == (1, 2)
    assert adapters.get("support-bot")["id"] == r2.adapter_id
    assert adapters.get("support-bot@1")["id"] == r1.adapter_id
    assert [r["version"] for r in adapters.list_adapters("support-bot")] == [1, 2]

    # registering the same adapter again does not make a new version
    again = adapters.register(r1, name="support-bot")
    assert again["id"] == r1.adapter_id and again["version"] == 1

    # the registry keeps its own copy: the run can be deleted
    shutil.rmtree(r1.run_path)
    model, base, rec = adapters.load("support-bot@1")
    assert rec["dataset_id"] == r1.dataset_id and base.id == r1.base_id
    model.eval()
    r1.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(**_x(base)).logits, r1.model(**_x(base)).logits)

    with pytest.raises(adapters.AdapterNotFoundError):
        adapters.get("support-bot@9")
    with pytest.raises(adapters.AdapterNotFoundError):
        adapters.get("ad_0000000000000000")
    with pytest.raises(ValueError, match="invalid adapter name"):
        _train(model_dir, tmp_path, name="bad name!")


def test_unnamed_and_unregistered(model_dir, tmp_path):
    r = _train(model_dir, tmp_path)
    assert r.adapter_id and r.name is None and r.version is None
    r2 = _train(model_dir, tmp_path, register=False, seed=3)
    assert r2.adapter_id is None
    assert len(adapters.list_adapters()) == 1
    rec = adapters.register(r2.adapter_dir, name="later")
    assert rec["version"] == 1 and rec["run_path"] == str(r2.run_path)


def test_base_must_match(model_dir, tmp_path):
    r = _train(model_dir, tmp_path)
    other = _tiny_model(tmp_path / "m2", seed=5, n_embd=64, n_layer=2, n_head=4)
    with pytest.raises(adapters.BaseMismatchError):
        adapters.load(r.adapter_id, other)
    model, base, _ = adapters.load(r.adapter_id, other, allow_mismatch=True)
    assert base.id != r.base_id
    with pytest.raises(ValueError, match="already has LoRA layers"):
        ns.tune.lora(base, _rows(20), runs_dir=tmp_path / "runs", verbose=False)


def test_resume_records_parent_and_lineage(model_dir, tmp_path):
    first = _train(model_dir, tmp_path, name="bot", r=4, alpha=8)
    second = _train(model_dir, tmp_path, name="bot", resume_from="bot", data=_rows(80, seed=2))
    assert second.parent_adapter == first.adapter_id and second.version == 2
    assert second.config["r"] == 4 and second.config["alpha"] == 8  # taken from the parent adapter
    third = _train(model_dir, tmp_path, resume_from=second.adapter_id)

    lin = ns.tune.lineage(third.adapter_id)
    assert [p["id"] for p in lin["parents"]] == [second.adapter_id, first.adapter_id]
    assert lin["base"]["id"] == first.base_id and lin["dataset"]["id"] == third.dataset_id
    assert lin["eval_dataset"] is None
    assert [c["id"] for c in ns.tune.lineage(first.adapter_id)["children"]] == [second.adapter_id]
    text = ns.tune.format_lineage(lin)
    assert third.adapter_id in text and "parent" in text and first.adapter_id in text and "bot v1" in text

    other_base = ns.tune.load_base(_tiny_model(tmp_path / "m3", seed=9, n_embd=64, n_layer=2, n_head=4))
    with pytest.raises(ValueError, match="was trained on base"):
        ns.tune.lora(other_base, _rows(20), resume_from="bot", runs_dir=tmp_path / "runs", verbose=False)


def test_export_adapter_and_merged(model_dir, tmp_path):
    r = _train(model_dir, tmp_path, name="exp")
    out = adapters.export("exp", tmp_path / "out_adapter")
    assert (out / "adapter_config.json").is_file() and (out / "adapter_model.safetensors").is_file()
    assert json.loads((out / "neuralsurgeon.json").read_text())["lineage"]["adapter"]["id"] == r.adapter_id
    with pytest.raises(FileExistsError):
        adapters.export("exp", out)

    merged = adapters.export("exp", tmp_path / "out_merged", merged=True)
    assert (merged / "model.safetensors").is_file() and (merged / "tokenizer.json").is_file()
    from transformers import AutoModelForCausalLM

    plain = AutoModelForCausalLM.from_pretrained(merged).eval()
    assert not any("lora_" in n for n, _ in plain.named_modules())
    base = ns.tune.load_base(model_dir, register=False)
    r.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(plain(**_x(base)).logits, r.model(**_x(base)).logits, atol=1e-4, rtol=1e-4)


def test_adapters_from_failed_runs_are_blocked(model_dir, tmp_path):
    r = _train(model_dir, tmp_path, name="risky")
    # simulate a run whose debugger reported an error
    reg = ns.tune.Registry()
    rec = reg.get("adapters", r.adapter_id)
    rec["ok"] = False
    rec["findings"] = [{"detector": "nonfinite", "severity": "error", "title": "NaN loss", "step": 3}]
    (reg.root / "registry" / "adapters" / f"{r.adapter_id}.json").write_text(json.dumps(rec))
    with pytest.raises(adapters.AdapterBlockedError, match="NaN loss"):
        adapters.load("risky")
    with pytest.raises(adapters.AdapterBlockedError):
        adapters.export("risky", tmp_path / "o")
    adapters.load("risky", force=True)
    assert "ERRORS" in ns.tune.format_lineage(ns.tune.lineage("risky"))


def test_cli_adapters(model_dir, tmp_path, capsys):
    from neuralsurgeon.cli import main

    r = _train(model_dir, tmp_path, name="cli-bot")
    assert main(["tune", "adapters"]) == 0
    assert r.adapter_id in capsys.readouterr().out
    assert main(["tune", "adapters", "--name", "cli-bot", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["version"] == 1
    assert main(["tune", "list", "adapters"]) == 0
    assert "cli-bot v1" in capsys.readouterr().out
    assert main(["tune", "lineage", "cli-bot"]) == 0
    out = capsys.readouterr().out
    assert "base" in out and r.base_id in out
    assert main(["tune", "export", "cli-bot", str(tmp_path / "e")]) == 0
    assert (tmp_path / "e" / "adapter_config.json").is_file()

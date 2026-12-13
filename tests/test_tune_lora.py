"""LoRA fine-tuning (T2) on tiny locally built models: no network, CPU only."""

from __future__ import annotations

import json
import random

import pytest
import torch

import neuralsurgeon as ns

pytest.importorskip("peft")
pytest.importorskip("transformers")

from test_tune import _tiny_model


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALSURGEON_HOME", str(tmp_path / "home"))


def _rows(n, seed=0):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        xs = [rnd.randrange(30) for _ in range(4)]
        out.append({"prompt": " ".join(f"w{x}" for x in xs), "completion": " ".join([f"w{(xs[0] * 7) % 30}"] * 3)})
    return out


@pytest.fixture
def base(tmp_path):
    return ns.tune.load_base(_tiny_model(tmp_path / "m", n_embd=64, n_layer=2, n_head=4))


def _serious(res):
    return [(f["detector"], f["severity"]) for f in res.findings if f["severity"] != "info"]


def test_healthy_lora_run(base, tmp_path):
    res = ns.tune.lora(
        base, _rows(300), runs_dir=tmp_path / "runs", lr=5e-3, epochs=2, batch_size=16, eval_every=5, verbose=False
    )
    assert res.ok and _serious(res) == []
    assert res.steps == 34  # 270 training rows / 16 per step, 2 epochs
    assert res.best_eval_loss is not None and res.eval_loss is not None
    curve = ns.open(res.run_path).scalar("eval/loss")[1]
    assert curve[-1] < curve[0]  # it learned something
    assert res.base_id == base.id and res.dataset_id.startswith("ds_")

    meta = json.loads((res.adapter_dir / "neuralsurgeon.json").read_text())
    assert meta["base_id"] == base.id and meta["kind"] == "lora-adapter" and meta["ok"]
    assert meta["meta"]["train_rows"] == 270 and meta["meta"]["eval_rows"] == 30
    assert 0 < meta["meta"]["trainable_params"] < meta["meta"]["total_params"]

    # the saved adapter reproduces the trained model's outputs
    from peft import PeftModel

    fresh = ns.tune.load_base(base.info.source, register=False)
    reloaded = PeftModel.from_pretrained(fresh.model, res.adapter_dir).eval()
    res.model.eval()
    x = base.tokenizer(["w1 w2 w3 w4"], return_tensors="pt")
    with torch.no_grad():
        torch.testing.assert_close(reloaded(**x).logits, res.model(**x).logits)


def test_frozen_base_records_only_adapter_params(base, tmp_path):
    res = ns.tune.lora(base, _rows(60), runs_dir=tmp_path / "runs", max_steps=6, profile="full", verbose=False)
    run = ns.open(res.run_path)
    grads = {t.name for t in run.tensors if t.kind == "grad"}
    assert grads and all("lora_" in n for n in grads)


def test_learning_rate_far_too_high_is_reported(base, tmp_path):
    # with gradient clipping and Adam, a huge LR does not blow up: the model is knocked
    # back to a uniform prediction and stays there
    res = ns.tune.lora(base, _rows(120), runs_dir=tmp_path / "runs", lr=50.0, max_steps=80, verbose=False)
    found = {d for d, _ in _serious(res)}
    assert found & {"nonfinite", "exploding_gradients", "loss_dynamics", "loss_at_chance"}, res.findings


def test_prompts_longer_than_max_length(base, tmp_path):
    long = [{"prompt": " ".join(["w1"] * 20), "completion": "w2 w3"} for _ in range(20)]
    with pytest.raises(ValueError, match="whole target"):
        ns.tune.lora(base, long, runs_dir=tmp_path / "runs", max_length=16, verbose=False)
    res = ns.tune.lora(
        base, long[:4] + _rows(36), runs_dir=tmp_path / "runs", max_length=16, max_steps=4, verbose=False
    )
    assert res.truncated_rows >= 3 and res.rows_without_target >= 3


def test_grad_accum_and_eval_data(base, tmp_path):
    res = ns.tune.lora(
        base,
        _rows(64),
        eval_data=_rows(16, seed=1),
        runs_dir=tmp_path / "runs",
        batch_size=8,
        grad_accum=2,
        epochs=1,
        verbose=False,
    )
    assert res.steps == 4 and _serious(res) == []
    meta = json.loads((res.adapter_dir / "neuralsurgeon.json").read_text())["meta"]
    assert meta["eval_rows"] == 16 and meta["eval_dataset_id"].startswith("ds_")


def test_text_and_chat_rows(base, tmp_path):
    tok = base.tokenizer
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tok.add_tokens(["user", "assistant"])
    base.model.resize_token_embeddings(len(tok))
    chats = [
        {"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}]}
        for r in _rows(24)
    ]
    texts = [{"text": r["prompt"] + " " + r["completion"]} for r in _rows(24)]
    res = ns.tune.lora(base, chats + texts, runs_dir=tmp_path / "runs", max_steps=3, verbose=False)
    assert res.steps == 3
    with pytest.raises(ValueError, match="none of the fields"):
        fresh = ns.tune.load_base(base.info.source, register=False)
        ns.tune.lora(fresh, [{"q": "x"}] * 4, runs_dir=tmp_path / "runs", max_steps=1, verbose=False)


def test_sequence_classification(tmp_path):
    path = _tiny_model(tmp_path / "m", n_embd=64, n_layer=2, n_head=4)
    rnd = random.Random(0)
    rows = []
    for _ in range(120):
        w = rnd.randrange(30)
        rows.append({"text": f"w{w} w{rnd.randrange(30)}", "label": ["low", "mid", "high"][w % 3]})
    with pytest.raises(ValueError, match="num_labels=3"):
        ns.tune.lora(ns.tune.load_base(path, task="seq-cls"), rows, runs_dir=tmp_path / "runs", verbose=False)
    b = ns.tune.load_base(path, task="seq-cls", num_labels=3)
    res = ns.tune.lora(b, rows, runs_dir=tmp_path / "runs", lr=5e-3, epochs=3, verbose=False)
    assert res.label_map == {"high": 0, "low": 1, "mid": 2}
    assert _serious(res) == []


def test_config_validation(base, tmp_path):
    with pytest.raises(ValueError, match="scheduler"):
        ns.tune.lora(base, _rows(10), runs_dir=tmp_path / "runs", scheduler="step", verbose=False)
    with pytest.raises(TypeError):
        ns.tune.lora(base, _rows(10), runs_dir=tmp_path / "runs", learning_rate=1e-3, verbose=False)
    cfg = ns.tune.LoraConfig(lr=1e-3, r=4)
    assert cfg.r == 4 and ns.tune.default_device().type in ("cpu", "cuda", "mps")


def test_step_hook_sets_the_logged_learning_rate(base, tmp_path):
    seen = []

    def hook(step, opt):
        seen.append(step)
        if step >= 3:
            for g in opt.param_groups:
                g["lr"] *= 10

    res = ns.tune.lora(
        base,
        _rows(60),
        runs_dir=tmp_path / "runs",
        lr=1e-3,
        max_steps=6,
        scheduler="constant",
        step_hook=hook,
        verbose=False,
    )
    assert seen == list(range(6))
    lrs = ns.open(res.run_path).scalar("lr")[1]
    assert lrs.tolist() == pytest.approx([1e-3] * 3 + [1e-2] * 3)

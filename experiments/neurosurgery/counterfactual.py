"""Experiment D: counterfactual surgery with Replay.

The faulty run is recorded with snapshots: a LoRA run whose LR schedule is broken
(x50 from step 30, as a LambdaLR the snapshots restore). From the snapshot at the
step-30 boundary, Replay re-runs the same batches under several interventions and
an unchanged control, so each intervention is compared with what would have
happened without it, on identical data and state.

Replay is first checked against the recording (`verify`): only if it reproduces
the recorded losses is a difference between arms attributable to the intervention.

    python counterfactual.py MODEL OUT.json --data DATA_DIR [--revision R] [--steps 70] [--fault-step 30] [--arms D|BC]

--arms BC runs Experiments B (gradient clipping at moderate thresholds) and C
(freezing the adapter in the early half, the late half or all decoder layers)
from the same recording design.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import evaluate as ev
import torch

import neuralsurgeon as ns
from neuralsurgeon.store import json_safe
from neuralsurgeon.tune.lora import LoraConfig, _collate, _encode_lm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--data", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--fault-step", type=int, default=30)
    ap.add_argument("--fault-factor", type=float, default=50.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--test-limit", type=int, default=40)
    ap.add_argument(
        "--arms",
        choices=["D", "BC"],
        default="D",
        help="D: rate, scale, clip and decay fixes; BC: gradient clipping (B) and per-layer freezing (C)",
    )
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    from peft import LoraConfig as PeftLora
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, dtype=torch.float32, use_safetensors=True, trust_remote_code=False
    )
    # dropout 0: no randomness inside a step, so replay can be exact
    model = get_peft_model(base, PeftLora(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM"))
    cfg = LoraConfig(max_length=256)
    data = Path(a.data)
    train = ev.read_rows(str(data / "train.jsonl"))
    val = ev.read_rows(str(data / "validation.jsonl"))
    test = ev.read_rows(str(data / "test.jsonl"), a.test_limit)
    enc = [_encode_lm(r, tok, cfg)[:2] for r in train]
    order = list(range(len(enc)))
    random.Random(0).shuffle(order)
    val_batches = [
        _collate([_encode_lm(r, tok, cfg)[:2] for r in val[i : i + 8]], tok.pad_token_id, False, torch.device("cpu"))
        for i in range(0, len(val), 8)
    ]

    def batch_at(step: int):
        idx = [order[(step * a.batch + k) % len(order)] for k in range(a.batch)]
        return _collate([enc[i] for i in idx], tok.pad_token_id, False, torch.device("cpu"))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: a.fault_factor if s >= a.fault_step else 1.0)

    def train_step(m, o, batch):
        loss = m(**batch).loss
        o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        o.step()
        sched.step()
        return loss

    def val_loss(m) -> float:
        m.eval()
        tot = n = 0.0
        with torch.no_grad():
            for b in val_batches:
                k = int((b["labels"] != -100).sum())
                tot += float(m(**b).loss) * k
                n += k
        m.train()
        return tot / n

    scores: list[dict] = []

    def eval_fn(m) -> float:
        v = val_loss(m)
        tok.padding_side = "left"
        m.eval()
        r = ev.evaluate(m, tok, torch.device("cpu"), test, batch=8)
        m.train()
        tok.padding_side = "right"
        scores.append({"val_loss": v, **{k: r["metrics"][k] for k in ("exact_match", "json_valid", "items_exact")}})
        return v

    runs = Path(a.runs or Path(a.out).parent / "cf-runs")
    t0 = time.time()
    model.train()
    with ns.inspect(
        model,
        opt,
        run="faulty-recorded",
        runs_dir=runs,
        snapshot_every=10,
        keep_snapshots=100,
        state={"scheduler": sched},
        profile="light",
        verbose=False,
    ) as s:
        for step in range(a.steps):
            train_step(model, opt, batch_at(step))
    path = s.path
    record_s = time.time() - t0

    rp = ns.Replay(path, model, opt, train_step, batch_at, state={"scheduler": sched})
    start = a.fault_step + 1  # intervene at the boundary after the first faulty update, as the live arms did
    check = rp.verify(start, min(start + 9, a.steps - 1))
    if a.arms == "D":
        arms = {
            "restore_lr": {"lr": a.lr},
            "lr_scale_0.1": {"lr_scale": 0.1},
            "clip_0.01": {"clip_grad_norm": 0.01},
            "weight_decay_0.1": {"weight_decay": 0.1},
        }
    else:
        # B: gradient surgery at moderate thresholds. C: stop updating the adapter in some
        # layers (freezing whole decoder layers; their base weights are frozen already).
        n_layers = base.config.num_hidden_layers
        layer = "base_model.model.model.layers.{}".format
        half = n_layers // 2
        arms = {
            "clip_0.3": {"clip_grad_norm": 0.3},  # the recorded step already clips at 1.0
            "clip_0.1": {"clip_grad_norm": 0.1},
            "freeze_early_half": {"freeze": [layer(i) for i in range(half)]},
            "freeze_late_half": {"freeze": [layer(i) for i in range(half, n_layers)]},
            "freeze_all": {"freeze": [layer(i) for i in range(n_layers)]},
        }
    t1 = time.time()
    res = ns.experiment(rp, arms, start=start, horizon=a.steps - start, eval_fn=eval_fn)
    names = ["control", *arms]  # experiment() runs the control first, then the arms in order
    out = {
        "model": a.model,
        "revision": a.revision,
        "settings": vars(a),
        "replay_check": {
            k: getattr(check, k) for k in ("status", "start", "stop", "compared", "first_mismatch", "max_abs_diff")
        },
        "start": start,
        "horizon": a.steps - start,
        "notes": res.notes,
        "arms": {},
        "record_seconds": record_s,
        "experiment_seconds": time.time() - t1,
    }
    it = iter(scores)  # eval_fn runs only for arms that neither diverged nor raised
    for name in names:
        r0 = res.arms[name].runs[0]
        sc = next(it) if r0.diverged_at is None and r0.error is None else None
        out["arms"][name] = {
            "changes": arms.get(name),
            "eval": sc,
            "tail_train_loss": sum(list(r0.losses.values())[-5:]) / max(1, len(list(r0.losses.values())[-5:])),
            "diverged_at": r0.diverged_at,
            "error": r0.error,
            "status": "failed" if r0.error else "diverged" if r0.diverged_at is not None else "ok",
        }
        if name != "control":
            out["arms"][name]["delta_vs_control"] = res.delta(name)
    Path(a.out).write_text(json.dumps(json_safe(out), indent=1, default=str, allow_nan=False) + "\n")
    print(json.dumps(json_safe({k: v for k, v in out.items() if k != "settings"}), indent=1, default=str))


if __name__ == "__main__":
    main()

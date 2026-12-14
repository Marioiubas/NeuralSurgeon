"""One arm of Experiment A (live learning-rate surgery).

Arms (same model, data, seed and data order; only the fault and the response differ):
  baseline  no training: the base model's held-out scores
  healthy   LoRA at the configured learning rate
  faulty    the learning rate is multiplied by --fault-factor from --fault-step on
            (a planted schedule fault); nobody intervenes
  agent     faulty, with watch mode holding training when a finding appears; an
            agent connected over MCP (policy-limited, journaled) decides what to do
  policy    faulty, with a predetermined rule instead of an agent: on the first
            hold, scale LoRA updates by --policy-scale, then resume

    python run_arm.py ARM --model M --data DATA_DIR --out OUT_DIR [--revision REV] [--steps 120] ...

Writes OUT_DIR/<arm>.json: settings, model revision, dataset IDs, the loss and
learning-rate curves, findings, the surgery history, the agent journal and the
held-out evaluation. The base weights are never written; each arm's adapter is
saved in its own run directory.
"""

from __future__ import annotations

import argparse
import json
import platform
import threading
import time
from pathlib import Path

import evaluate as ev

import neuralsurgeon as ns
from neuralsurgeon.mcp import SurgeryPolicy, Tools
from neuralsurgeon.store import Run, json_safe

HERE = Path(__file__).resolve().parent
TRIGGERS = {"loss_dynamics", "exploding_gradients", "nonfinite", "lr_jump"}


def policy_responder(runs: Path, run: str, policy: SurgeryPolicy, scale: float, stop: threading.Event, log: list):
    """The predetermined rule, through the same MCP tools, policy and journal as the agent."""
    tools = Tools(runs, allow_surgery=True, policy=policy)
    acted = False
    while not stop.is_set():
        time.sleep(0.5)
        try:
            st = tools.live_status(run)
        except Exception:
            continue
        review = st.get("review") if isinstance(st, dict) else None
        if not (st.get("paused") and review):
            continue
        findings = review.get("findings", [])
        hit = [f for f in findings if f.get("detector") in TRIGGERS]
        if hit and not acted:
            r = tools.surgery(
                run,
                "lr_scale",
                {"value": scale, "params": "*lora_*"},
                reason=f"predetermined rule: {hit[0]['detector']} finding -> scale LoRA updates by {scale}",
                evidence={"findings": [f.get("title") for f in hit]},
            )
            log.append({"t": time.time(), "action": "lr_scale", "result": r})
            acted = True
        tools.surgery(run, "resume", {}, reason="predetermined rule: continue after review")
        log.append({"t": time.time(), "action": "resume", "step": review.get("step")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["baseline", "healthy", "faulty", "agent", "policy"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--fault-step", type=int, default=30)
    ap.add_argument("--fault-factor", type=float, default=50.0)
    ap.add_argument("--policy-scale", type=float, default=0.1)
    ap.add_argument("--watch-every", type=int, default=5)
    ap.add_argument("--review-timeout", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-limit", type=int)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs or out / "runs")
    data = Path(a.data)
    manifest = json.loads((data / "manifest.json").read_text())
    name = f"{a.arm}{a.tag}"
    t0 = time.time()
    base = ns.tune.load_base(a.model, revision=a.revision, dtype=a.dtype)
    tok = base.tokenizer
    result: dict = {
        "arm": a.arm,
        "settings": vars(a),
        "model": a.model,
        "base_id": base.id,
        "revision": base.info.revision,
        "datasets": manifest["splits"],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": __import__("torch").__version__,
            "transformers": __import__("transformers").__version__,
            "neuralsurgeon": ns.__version__,
        },
    }

    model = base.model
    if a.arm != "baseline":
        fault = a.arm != "healthy"

        def step_hook(step, opt):
            if fault and step >= a.fault_step:
                for g in opt.param_groups:
                    g["lr"] *= a.fault_factor

        pause = a.arm in ("agent", "policy")
        watch = {
            "every": a.watch_every,
            "severity": "warning",
            "pause": pause,
            "timeout": a.review_timeout,
            "on_timeout": "continue",
            "detectors": sorted(TRIGGERS),
        }
        policy = SurgeryPolicy.load(HERE / "policy.json")
        stop, plog = threading.Event(), []
        if a.arm == "policy":
            th = threading.Thread(
                target=policy_responder, args=(runs, name, policy, a.policy_scale, stop, plog), daemon=True
            )
            th.start()
        res = ns.tune.lora(
            base,
            str(data / "train.jsonl"),
            eval_data=str(data / "validation.jsonl"),
            runs_dir=runs,
            run=name,
            lr=a.lr,
            max_steps=a.steps,
            batch_size=a.batch,
            max_length=a.max_length,
            eval_every=10,
            seed=a.seed,
            scheduler="constant",
            warmup_steps=0,
            watch=watch,
            step_hook=step_hook,
            register=False,
            name=None,
        )
        stop.set()
        model = res.model
        run = Run(res.run_path)
        steps, loss = run.scalar("loss")
        lsteps, lrs = run.scalar("lr")
        esteps, evl = run.scalar("eval/loss")
        events = [e for e in run.events if e.get("type") in ("surgery", "watch_finding", "watch_error", "stopped")]
        jpath = res.run_path / "agent_journal.jsonl"
        result.update(
            run_path=str(res.run_path),
            adapter_dir=str(res.adapter_dir),
            steps=res.steps,
            train_loss_tail=res.train_loss,
            eval_loss_final=res.eval_loss,
            best_eval_loss=res.best_eval_loss,
            stopped_reason=res.stopped_reason,
            curves={
                "loss": [[int(s), float(v)] for s, v in zip(steps, loss)],
                "lr": [[int(s), float(v)] for s, v in zip(lsteps, lrs)],
                "eval_loss": [[int(s), float(v)] for s, v in zip(esteps, evl)],
            },
            findings=[{k: f.get(k) for k in ("detector", "severity", "title", "step")} for f in res.findings],
            events=events,
            journal=[json.loads(x) for x in jpath.read_text().splitlines()] if jpath.exists() else [],
            policy_log=plog,
            memory=res.memory,
            train_seconds=res.seconds,
        )
    tok.padding_side = "left"
    model.eval()
    dev = next(model.parameters()).device
    for split in ("validation", "test"):
        rows = ev.read_rows(str(data / f"{split}.jsonl"), a.eval_limit)
        r = ev.evaluate(model, tok, dev, rows, batch=8)
        r["samples"] = r["samples"][:20]
        result[f"eval_{split}"] = r
        print(split, json.dumps(r["metrics"]))
    result["seconds"] = time.time() - t0
    (out / f"{name}.json").write_text(
        json.dumps(json_safe(result), indent=1, default=str, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out / (name + '.json')}")


if __name__ == "__main__":
    main()

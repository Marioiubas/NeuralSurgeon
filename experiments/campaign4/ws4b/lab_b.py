"""Campaign IV WS4b: Recovery Lab follow-up (protocol amendment A5).

    python lab_b.py OUT_DIR            # seeds 10-19: clean + 3 faults x 5 responses
    python lab_b.py OUT_DIR --smoke    # plumbing check on calibration seed 100 only

Task, student, optimizer, batch order, fault timing and evaluation come unchanged from WS4
(experiments/campaign4/ws4/lab.py, A3). Magnitudes are reused from the A3 calibration.
What changes, as fixed in A5: every response except `none` removes the ongoing fault source
at TD (it assumes the fault was diagnosed); a `remove`-only control is added; the F2 surgery
re-initializes dead units in all three ReLU modules; the primary outcome is accuracy.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws4"))

import lab as a3  # noqa: E402

import neuralsurgeon as ns  # noqa: E402

RESPONSES = ("none", "remove", "rollback", "lr_cut", "surgery")
TEST_SEEDS = tuple(range(10, 20))
SURGERY = {
    "lr_spike": [{"op": "lr", "value": a3.LR}],
    "input_scale": [{"op": "reinit_dead", "module": m} for m in ("1", "3", "5")],
    "dead_layer": [{"op": "reinit_dead", "module": "3"}],
}


def run(seed: int, fault: str | None, mag: float | None, response: str, out: Path, analyze: bool = False) -> dict:
    torch.set_num_threads(1)
    xt, yt, xv, yv = a3.task()
    model = a3.student(seed)
    opt = torch.optim.SGD(model.parameters(), lr=a3.LR, momentum=0.9)
    idx = a3.order(seed, len(xt))
    name = f"s{seed}-{fault or 'clean'}-{mag}-{response}"
    ckpts: dict[int, tuple[dict, dict]] = {}
    curve: dict[int, tuple[float, float]] = {}
    surgery_res: list = []
    fault_on, lr_override, executed, step, cut_until = fault is not None, False, 0, 0, -1
    t_start = time.perf_counter()
    with ns.inspect(model, opt, run=name, runs_dir=str(out / "runs"), analyze=analyze, verbose=False) as s:
        while step < a3.T:
            if step % a3.CKPT_EVERY == 0:
                ckpts[step] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
            if fault is not None and step == a3.TD and response != "none" and fault_on:
                fault_on = False  # diagnosed: the ongoing fault source is removed (A5)
                if response == "rollback":
                    back = max(k for k in ckpts if k <= a3.T0 - 1)
                    model.load_state_dict(ckpts[back][0])
                    opt.load_state_dict(ckpts[back][1])
                    step = back
                    continue
                if response == "lr_cut":
                    cut_until = a3.TD + 100
                if response == "surgery":
                    for cmd in SURGERY[fault]:
                        surgery_res.append(s.surgeon.apply(dict(cmd)))
                    if fault == "lr_spike":
                        lr_override = True
            if not lr_override:
                lr = a3.LR
                if fault_on and fault == "lr_spike" and a3.T0 <= step < a3.T0 + a3.WINDOW:
                    lr *= mag
                if step < cut_until:
                    lr *= 0.1
                for gr in opt.param_groups:
                    gr["lr"] = lr
            if fault_on and fault == "dead_layer" and step == a3.T0:
                with torch.no_grad():
                    model[2].bias.fill_(-mag)
            xb, yb = xt[idx[step]], yt[idx[step]]
            if fault_on and fault == "input_scale" and a3.T0 <= step < a3.T0 + a3.WINDOW:
                xb = xb * mag
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            s.log(loss=loss)
            opt.step()
            executed += 1
            step += 1
            if step % a3.EVAL_EVERY == 0 or step == a3.T:
                curve[step] = a3.evaluate(model, xv, yv)
    L, acc = curve[a3.T]
    fin = math.isfinite(L)
    late = [v[0] for k, v in curve.items() if k >= a3.T - 250 and math.isfinite(v[0])]
    rec = {
        "seed": seed,
        "fault": fault,
        "mag": mag,
        "response": response,
        "final_val_acc": acc if fin else None,
        "final_val_acc_status": "ok" if fin else "non_finite_loss",
        "final_val_loss": L if fin else None,
        "min_val_loss_last_250": min(late) if late else None,
        "curve": {k: [v[0] if math.isfinite(v[0]) else None, v[1]] for k, v in curve.items()},
        "steps_executed": executed,
        "extra_steps": executed - a3.T,
        "wall_s": time.perf_counter() - t_start,
        "surgery": surgery_res or None,
    }
    if analyze:
        fj = Path(s.path) / "findings.json"
        found = json.loads(fj.read_text()) if fj.exists() else []
        after = sorted((f for f in found if f.get("step") is not None and f["step"] >= a3.T0), key=lambda f: f["step"])
        rec["detection"] = (
            {"detector": after[0]["detector"], "step": after[0]["step"], "latency": after[0]["step"] - a3.T0}
            if after
            else {"detector": None, "step": None, "latency": None, "status": "not_detected"}
        )
    return rec


def main() -> None:
    out = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    cal = json.loads((HERE.parents[2] / "benchmarks/open_models/campaign4/ws4/calibration.json").read_text())
    mags = {f: cal["faults"][f]["chosen"] for f in a3.FAULTS}
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (out / "magnitudes.json").write_text(json.dumps({"source": "A3 calibration (ws4)", **mags}, indent=1) + "\n")
    for seed in (100,) if smoke else TEST_SEEDS:
        f = raw / f"s{seed}-clean.json"
        if not f.exists():
            f.write_text(json.dumps(run(seed, None, None, "none", out), indent=1) + "\n")
        for fault in a3.FAULTS:
            for resp in RESPONSES:
                f = raw / f"s{seed}-{fault}-{resp}.json"
                if f.exists():
                    continue
                r = run(seed, fault, mags[fault], resp, out, analyze=resp == "none")
                f.write_text(json.dumps(r, indent=1) + "\n")
                print(seed, fault, resp, r["final_val_acc"], [x["ok"] for x in r["surgery"] or []], flush=True)


if __name__ == "__main__":
    main()

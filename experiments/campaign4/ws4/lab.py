"""Campaign IV WS4: Forma Recovery Lab, first controlled study (protocol amendment A3).

    python lab.py calibrate OUT_DIR          # fault magnitudes on calibration seeds 100-102
    python lab.py test OUT_DIR               # seeds 0-9: clean + 3 faults x 4 responses

A small MLP learns a synthetic teacher task. A fault is injected at T0; a response is
applied at TD = T0 + 5 (fixed delay: this compares responses, not detectors). Every run
is recorded with neuralsurgeon.inspect; surgery goes through the session's Surgeon.apply.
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
from torch import nn

import neuralsurgeon as ns

T, T0, DELAY, WINDOW, CKPT_EVERY, EVAL_EVERY = 1500, 400, 5, 50, 100, 50
TD = T0 + DELAY
LR, BS = 0.05, 64
FAULTS = ("lr_spike", "input_scale", "dead_layer")
RESPONSES = ("none", "rollback", "lr_cut", "surgery")
GRID = {"lr_spike": (10, 30, 100), "input_scale": (10, 50, 200), "dead_layer": (2, 5, 10)}
CAL_SEEDS, TEST_SEEDS = (100, 101, 102), tuple(range(10))
SURGERY = {
    "lr_spike": {"op": "lr", "value": LR},
    "input_scale": {"op": "clip", "max_norm": 1.0},
    "dead_layer": {"op": "reinit_dead", "module": "3"},  # the second hidden layer's ReLU
}


def task() -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(12345)
    teacher = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 4))
    with torch.no_grad():
        for p in teacher.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (1.5 / math.sqrt(p.shape[-1])))
        x = torch.randn(8192 + 2048, 32, generator=g)
        y = teacher(x).argmax(1)
    return x[:8192], y[:8192], x[8192:], y[8192:]


def student(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(32, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 4),
    )


def order(seed: int, n: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(10_000 + seed)
    per_epoch = n // BS
    perms = [torch.randperm(n, generator=g) for _ in range(T // per_epoch + 2)]
    return [perms[s // per_epoch][(s % per_epoch) * BS : (s % per_epoch + 1) * BS] for s in range(T)]


@torch.no_grad()
def evaluate(model, x, y) -> tuple[float, float]:
    out = model(x)
    loss = F.cross_entropy(out, y).item()
    return loss, (out.argmax(1) == y).float().mean().item()


def run(seed: int, fault: str | None, mag: float | None, response: str, out: Path, analyze: bool = False) -> dict:
    """One training run. fault None = clean. Returns curves, final metrics, cost and the surgery result."""
    torch.set_num_threads(1)
    xt, yt, xv, yv = task()
    model = student(seed)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    idx = order(seed, len(xt))
    name = f"s{seed}-{fault or 'clean'}-{mag}-{response}"
    ckpts: dict[int, tuple[dict, dict]] = {}
    curve, surgery_res = {}, None
    fault_on, lr_override, executed, step = fault is not None, False, 0, 0
    cut_until = -1
    t_start = time.perf_counter()
    with ns.inspect(model, opt, run=name, runs_dir=str(out / "runs"), analyze=analyze, verbose=False) as s:
        while step < T:
            if step % CKPT_EVERY == 0:
                ckpts[step] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
            if fault_on and step == TD and response != "none":
                if response == "rollback":
                    back = max(k for k in ckpts if k <= T0 - 1)  # last checkpoint at or before step 399
                    model.load_state_dict(ckpts[back][0])
                    opt.load_state_dict(ckpts[back][1])
                    fault_on = False  # diagnosed: the fault is removed when training resumes
                    step = back
                    continue
                if response == "lr_cut":
                    cut_until = TD + 100
                if response == "surgery":
                    surgery_res = s.surgeon.apply(dict(SURGERY[fault]))
                    if fault == "lr_spike":
                        lr_override = True
            if not lr_override:
                lr = LR
                if fault_on and fault == "lr_spike" and T0 <= step < T0 + WINDOW:
                    lr *= mag
                if step < cut_until:
                    lr *= 0.1
                for gr in opt.param_groups:
                    gr["lr"] = lr
            if fault_on and fault == "dead_layer" and step == T0:
                with torch.no_grad():
                    model[2].bias.fill_(-mag)
            xb, yb = xt[idx[step]], yt[idx[step]]
            if fault_on and fault == "input_scale" and T0 <= step < T0 + WINDOW:
                xb = xb * mag
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            s.log(loss=loss)
            opt.step()
            executed += 1
            step += 1
            if step % EVAL_EVERY == 0 or step == T:
                curve[step] = evaluate(model, xv, yv)
    L, acc = curve[T]
    rec = {
        "seed": seed,
        "fault": fault,
        "mag": mag,
        "response": response,
        "final_val_loss": L if math.isfinite(L) else None,
        "final_val_loss_status": "ok" if math.isfinite(L) else "non_finite",
        "final_val_acc": acc if math.isfinite(L) else None,
        "curve": {k: [v[0] if math.isfinite(v[0]) else None, v[1]] for k, v in curve.items()},
        "steps_executed": executed,
        "extra_steps": executed - T,
        "wall_s": time.perf_counter() - t_start,
        "surgery": surgery_res,
        "run_dir": str(s.path),
    }
    if analyze:
        fj = Path(s.path) / "findings.json"
        found = json.loads(fj.read_text()) if fj.exists() else []
        after = sorted((f for f in found if f.get("step") is not None and f["step"] >= T0), key=lambda f: f["step"])
        rec["detection"] = (
            {"detector": after[0]["detector"], "step": after[0]["step"], "latency": after[0]["step"] - T0}
            if after
            else {"detector": None, "step": None, "latency": None, "status": "not_detected"}
        )
        rec["all_findings"] = [{"detector": f["detector"], "step": f.get("step")} for f in found]
    return rec


def calibrate(out: Path) -> dict:
    res: dict = {"grid": GRID, "seeds": CAL_SEEDS, "clean": {}, "faults": {}}
    for seed in CAL_SEEDS:
        res["clean"][seed] = run(seed, None, None, "none", out)["final_val_loss"]
    for fault in FAULTS:
        res["faults"][fault] = {"by_mag": {}}
        chosen = None
        for mag in GRID[fault]:
            hurt = []
            for seed in CAL_SEEDS:
                L = run(seed, fault, mag, "none", out)["final_val_loss"]
                hurt.append(L is None or 1.10 * res["clean"][seed] < L)
            res["faults"][fault]["by_mag"][mag] = {"hurt_seeds": sum(hurt)}
            print(fault, mag, hurt, flush=True)
            if chosen is None and sum(hurt) >= 2:
                chosen = mag
        res["faults"][fault]["chosen"] = chosen if chosen is not None else GRID[fault][-1]
        res["faults"][fault]["status"] = "ok" if chosen is not None else "no_magnitude_qualified_largest_used"
    return res


def test(out: Path) -> None:
    cal = json.loads((out / "calibration.json").read_text())
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for seed in TEST_SEEDS:
        f = raw / f"s{seed}-clean.json"
        if not f.exists():
            f.write_text(json.dumps(run(seed, None, None, "none", out), indent=1) + "\n")
        for fault in FAULTS:
            mag = cal["faults"][fault]["chosen"]
            for resp in RESPONSES:
                f = raw / f"s{seed}-{fault}-{resp}.json"
                if f.exists():
                    continue
                r = run(seed, fault, mag, resp, out, analyze=resp == "none")
                f.write_text(json.dumps(r, indent=1) + "\n")
                print(seed, fault, resp, r["final_val_loss"], flush=True)


def main() -> None:
    what, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if what == "calibrate":
        (out / "calibration.json").write_text(json.dumps(calibrate(out), indent=1) + "\n")
    else:
        test(out)


if __name__ == "__main__":
    main()

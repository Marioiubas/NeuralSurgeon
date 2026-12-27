"""ANR-1: five faults, ten responses, one tiny network (ANR1_REGISTRATION.md).

    python anr1.py practice OUT               # seeds 200-204, writes OUT/config.json
    python anr1.py recorder OUT               # V2 on seeds 200-202, writes OUT/recorder.json
    python anr1.py run OUT SEED [SEED ...]    # writes OUT/raw/SEED.jsonl.gz, 41 runs each

One run = one line: its losses on the validation examples as [steps executed, step of the
model, loss], and what the checks V1 to V4 need. A loss that is not a number is null.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns

T, END, RESPOND, EVERY, BS = 2000, 4000, 985, 20, 64
OLD, FAST = 600, 980  # when the old damage and the fast faults begin
NEAR, FAR, LATE = (940, 960, 980), (0, 500), (700, 800, 900)
SITUATIONS = {
    "S1": ("spike", NEAR),
    "S2": ("spike", FAR),
    "S3": ("data", NEAR),
    "S4": ("units", LATE),
    "S5": ("memory", LATE),
}
IN_PLACE = ("nothing", "lr-cut", "reinit", "reset", "repair", "repair-cut")
GOING_BACK = ("back", "back-far", "back-new")
GRID = {"spike": (10, 30, 100), "data": (10, 50, 200), "units": (0.5, 0.75, 0.9), "memory": (1e2, 1e4, 1e6)}
RELUS, HIDDEN = ("1", "3", "5"), (0, 2, 4)
PRACTICE, CHECK = (200, 201, 202, 203, 204), (205, 206, 207, 208, 209)
INPUTS = 8  # amendment 1


def teacher(width: int) -> nn.Sequential:
    g = torch.Generator().manual_seed(12345)
    net = nn.Sequential(nn.Linear(INPUTS, width), nn.Tanh(), nn.Linear(width, 4))
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (1.5 / math.sqrt(p.shape[-1])))
    return net.requires_grad_(False)


def student(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    n = 128
    return nn.Sequential(
        nn.Linear(INPUTS, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, 4)
    )


def batch(teach: nn.Module, seed: int, stream: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The batch of one step. Stream 0 is the data of the run, stream 1 the other data."""
    text = f"anr1|{seed}|{stream}|{step}"
    g = torch.Generator().manual_seed(int(hashlib.sha256(text.encode()).hexdigest()[:15], 16))
    x = torch.randn(BS, INPUTS, generator=g)
    return x, teach(x).argmax(1)


def digest(model: nn.Module, opt: torch.optim.Optimizer) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
        for k in ("exp_avg", "exp_avg_sq", "step"):
            if k in opt.state.get(p, {}):
                h.update(opt.state[p][k].numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def break_units(model: nn.Module, share: float, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for i in HIDDEN:
        bias = model[i].bias
        bias[torch.randperm(len(bias), generator=g)[: round(share * len(bias))]] = -1000.0


def one(cfg: dict, seed: int, fault: str | None, held: tuple, response: str, record: bool | None = None) -> dict:
    """One training run. `fault` None is the undisturbed run (or `restart`, which begins at step 985)."""
    torch.set_num_threads(1)
    began = time.perf_counter()
    teach, model = teacher(cfg["teacher"]), student(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    xv = torch.randn(8192, INPUTS, generator=torch.Generator().manual_seed(54321))
    yv = teach(xv).argmax(1)
    strength = cfg["strength"].get(fault)
    clean = fault is None and response == "nothing"
    needs = response in ("reinit", "repair", "repair-cut")
    record = (needs or (response == "nothing" and not clean)) if record is None else record
    keep, digests, losses, ops = {}, {}, [], []
    executed = step = stream = 0
    if response == "restart":
        executed, stream = RESPOND, 1
    responded, cut_until, bad = response == "restart", -1, [0, 0]
    with tempfile.TemporaryDirectory() as tmp:
        s = None
        if record:
            recorder = ns.inspect(model, opt, run="r", runs_dir=tmp, analyze=response == "nothing", verbose=False)
            s = recorder.__enter__()
        while True:
            if step % EVERY == 0 and step and (not losses or losses[-1][0] != executed):
                with torch.no_grad():
                    v = F.cross_entropy(model(xv), yv).item()
                losses.append([executed, step, v if math.isfinite(v) else None])
            if executed == (T if clean else END):
                break
            if fault == "units" and step == OLD and not responded:
                break_units(model, strength, seed)
            if fault == "memory" and step == OLD and not responded:
                for st in opt.state.values():
                    st["exp_avg_sq"].mul_(strength)
            if step in held and not responded:
                digests[step] = digest(model, opt)
                keep[step] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
            if step == T:
                digests[T] = digest(model, opt)
            if executed == RESPOND and not responded and not clean:
                responded = True
                if response in GOING_BACK:
                    to = min(held) if response == "back-far" else max(held)
                    model.load_state_dict(keep[to][0])
                    opt.load_state_dict(copy.deepcopy(keep[to][1]))
                    step, stream = to, int(response == "back-new")
                    continue
                if response == "other-data":  # only in practice: how large is the noise?
                    stream = 1
                if response in ("reset", "repair", "repair-cut"):
                    opt.state.clear()
                if needs:
                    ops = [s.surgeon.apply({"op": "reinit_dead", "module": m}) for m in RELUS]
                if response in ("lr-cut", "repair-cut"):
                    cut_until = executed + 100
            lr = cfg["lr"]
            if fault == "spike" and not responded and FAST <= step < FAST + 5:
                lr *= strength
            if executed < cut_until:
                lr *= 0.1
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batch(teach, seed, stream, step)
            if fault == "data" and stream == 0 and FAST <= step < FAST + 20:
                x = x * strength
                bad[int(responded)] += 1
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            if s:
                s.log(loss=loss)
            opt.step()
            executed += 1
            step += 1
        if clean:
            digests[T] = digest(model, opt)
        found = None
        if s:
            recorder.__exit__(None, None, None)
            f = Path(s.path) / "findings.json"
            if response == "nothing" and f.exists():
                found = sorted(
                    ({"detector": d["detector"], "step": d.get("step")} for d in json.loads(f.read_text())),
                    key=lambda d: (d["step"] is None, d["step"] or 0, d["detector"]),
                )
            events = [json.loads(z) for z in Path(s.path, "events.jsonl").read_text().splitlines()] if needs else []
            ops = [
                {"module": e["args"]["module"], "ok": e["ok"], "units": e.get("count")}
                for e in events
                if e.get("op") == "reinit_apply"
            ] or ops
    return {
        "seed": seed,
        "fault": fault,
        "response": response,
        "losses": losses,
        "digests": digests,
        "bad_batches": bad,
        "reinit": ops or None,
        "findings": found,
        "seconds": round(time.perf_counter() - began, 2),
    }


def runs_of(cfg: dict, seed: int):
    yield {"situations": [], **one(cfg, seed, None, NEAR + FAR + LATE, "nothing")}
    yield {"situations": list(SITUATIONS), **one(cfg, seed, None, (), "restart")}
    for fault in GRID:
        where = [k for k, (f, _) in SITUATIONS.items() if f == fault]
        held = tuple(sorted({c for k in where for c in SITUATIONS[k][1]}))
        for r in IN_PLACE:
            yield {"situations": where, **one(cfg, seed, fault, held if r == "nothing" else (), r)}
        for k in where:
            for r in GOING_BACK:
                yield {"situations": [k], **one(cfg, seed, fault, SITUATIONS[k][1], r)}


def average(five: list) -> float:
    a, b, c, d, e = five
    return (a + b + c + d + e) / 5  # not sum(): it rounds differently since Python 3.12


def lost(run: dict, clean: dict) -> int | None:
    """Section 4. None = not recovered."""

    def needed(losses: list, target: float) -> int | None:
        after = [x for x in losses if x[0] > RESPOND]
        for i in range(4, len(after)):
            five = [x[2] for x in after[i - 4 : i + 1]]
            if None not in five and average(five) <= target:
                return after[i][0]
        return None

    target = average([x[2] for x in clean["losses"][-5:]])
    n = needed(run["losses"], target)
    return None if n is None else n - needed(clean["losses"], target)


def practice(out: Path) -> None:
    with ProcessPoolExecutor(4) as pool:
        _practice(out, pool)


def _practice(out: Path, pool: ProcessPoolExecutor) -> None:
    def many(jobs: list) -> list:
        return [f.result() for f in [pool.submit(one, *j) for j in jobs]]

    out.mkdir(parents=True, exist_ok=True)
    cfg = {"teacher": 64, "lr": 3e-4, "strength": {}}
    seeds = PRACTICE + CHECK
    runs = many([(cfg, s, None, (), r) for r in ("nothing", "other-data") for s in seeds])
    clean = dict(zip(seeds, runs[: len(seeds)], strict=True))
    fresh = [clean[s]["losses"] for s in CHECK]
    still = statistics.median(sum(x[2] for x in z[70:75]) / sum(x[2] for x in z[95:100]) for z in fresh)
    noise = {s: lost(r, clean[s]) for s, r in zip(seeds, runs[len(seeds) :], strict=True)}
    size = statistics.median(abs(END if noise[s] is None else noise[s]) for s in CHECK)
    log: dict = {"loss_1500_over_2000": still, "noise": noise, "median_size_of_noise": size, "faults": {}}
    print(log, flush=True)
    if still < 1.05 or size > 50:
        cfg = None
    if cfg:
        for fault, row in GRID.items():
            log["faults"][fault] = []
            for strength in row:
                c = {**cfg, "strength": {fault: strength}}
                runs = many([(c, s, fault, (), "nothing", False) for s in PRACTICE])
                got = [lost(r, clean[s]) for r, s in zip(runs, PRACTICE, strict=True)]
                hurt = statistics.median(END if g is None else g for g in got)
                log["faults"][fault].append({"strength": strength, "lost": got})
                print(fault, log["faults"][fault][-1], flush=True)
                if hurt >= 400:
                    break
            cfg["strength"][fault] = strength
    (out / "practice.json").write_text(json.dumps(log, indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")


def recorder(out: Path) -> None:
    cfg = json.loads((out / "config.json").read_text())
    jobs = [(cfg, s, f, NEAR, "nothing", r) for s in PRACTICE[:3] for f in (None, "spike") for r in (True, False)]
    with ProcessPoolExecutor(4) as pool:
        runs = [f.result() for f in [pool.submit(one, *j) for j in jobs]]
    same = [
        a["losses"] == b["losses"] and a["digests"] == b["digests"] for a, b in zip(runs[::2], runs[1::2], strict=True)
    ]
    (out / "recorder.json").write_text(json.dumps({"seeds": PRACTICE[:3], "same": same}) + "\n")
    print("V2:", same)


def main() -> None:
    what, out = sys.argv[1], Path(sys.argv[2])
    if what == "practice":
        return practice(out)
    if what == "recorder":
        return recorder(out)
    cfg = json.loads((out / "config.json").read_text())
    (out / "raw").mkdir(exist_ok=True)
    for seed in map(int, sys.argv[3:]):
        to = out / "raw" / f"{seed}.jsonl.gz"
        if to.exists():
            continue
        text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in runs_of(cfg, seed))
        to.write_bytes(gzip.compress(text.encode(), mtime=0))
        print(seed, "done", flush=True)


if __name__ == "__main__":
    main()

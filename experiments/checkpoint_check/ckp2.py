"""CKP-2: recorded cases, and what going back to each snapshot costs (CKP2_REGISTRATION.md).

    python ckp2.py run OUT SEEDS.json CASE [CASE ...]   # writes OUT/raw/CASE.json.gz

A case is named KIND-FAMILY-NUMBER; kind `healthy` has no fault. SEEDS.json: {CASE: seed}. The
number modulo 3 picks the strength. The run is recorded by `ns.inspect`, as a user would do it.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import torch
from ckp2_world import END, EVERY, FAMILIES, HELD, R, World, digest, fit_world, loss_of, loss_on, network, new_run

import neuralsurgeon as ns

OUTSIDE = ("detectors", "newest", "jump", "best-loss")


class Case:
    """One run up to the decision, recorded in `folder`."""

    def __init__(self, world: World, folder: Path, fault=None, strength=None):
        self.world, self.fault, self.strength = world, fault, strength
        self.begin = random.Random(f"{world.name}|begin").randrange(701, 1451) if fault else None
        self.clean = (self.begin - 1) // 100 * 100 if fault else R  # the newest snapshot from before the fault
        model, opt = new_run(world.cfg, world.seed)
        settings = {"snapshot_every": 100, "keep_snapshots": len(HELD), "analyze": False, "control": False}
        with ns.inspect(model, optimizer=opt, runs_dir=folder, verbose=False, **settings) as session:
            for step in range(R + 1):
                acts = fault and self.begin <= step < self.begin + fault.length
                world.step(model, opt, step, 0, (fault, strength) if acts else None)
        self.path = Path(session.path)
        run = ns.open(self.path)
        assert tuple(run.snapshots()) == HELD
        self.held = {c: self._snapshot(run, c) for c in HELD}
        self.digests = {c: digest(*s) for c, s in self.held.items()}
        self.branches: dict = {}

    @staticmethod
    def _snapshot(run, c: int) -> tuple:
        raw = run.load_snapshot(c, restore_rng=False)
        return run.snapshot_model_state(c, snap=raw), raw["optimizers"][0]

    def measure(self) -> None:
        """Go on from every snapshot from the newest clean one up to the newest."""
        for c in range(self.clean, R + 1, 100):
            self.branches[c] = self.world.go_on(self.held[c], c) if self.fault else self.world.other

    def lost(self, snapshot: int) -> int | None:
        """An older snapshot than the newest clean one costs 100 steps more for each one back."""
        c = max(snapshot, self.clean)
        n = self.world.lost(self.branches[c])
        return None if n is None else n + c - snapshot


class View:
    """All that a choosing program gets (section 4): the run directory, the model and the examples."""

    def __init__(self, case: Case):
        torch.manual_seed(0)
        self.path, self.model = str(case.path), network(case.world.cfg)
        x, y = case.world.exam
        n = case.world.cfg["batch"]
        self.batches = [(x[i : i + n].clone(), y[i : i + n].clone()) for i in range(0, len(x), n)]

    @staticmethod
    def loss(model, batch):
        return loss_of(model(batch[0]), batch[1])


def newest(view) -> tuple[int, dict]:
    return max(ns.open(view.path).snapshots()), {}


def detectors(view) -> tuple[int, dict]:
    """The newest snapshot before the earliest finding, at least a warning, of what NeuralSurgeon reports today.

    Findings from before the oldest snapshot say nothing about which one to take.
    """
    held = ns.open(view.path).snapshots()
    found = ns.analyze(view.path, write=False)
    steps = {
        f["detector"]: f["step"]
        for f in reversed(found)
        if f["severity"] in ("warning", "error") and f.get("step") is not None and f["step"] > min(held)
    }
    if not steps:
        return max(held), {}
    return max(c for c in held if c < min(steps.values())), {"findings": steps}


JUMP = 7.5  # spreads


def jump(view, spreads: float | None = None) -> tuple[int, dict]:
    """The newest snapshot before the first jump of the training loss after the oldest one."""
    run = ns.open(view.path)
    held, loss = run.snapshots(), run.scalar("loss")[1].tolist()
    for step in range(min(held) + 1, len(loss)):
        before = loss[step - 100 : step]
        mean = sum(before) / 100
        spread = (sum((v - mean) ** 2 for v in before) / 100) ** 0.5
        if not loss[step] <= mean + (spreads or JUMP) * spread:
            return max(c for c in held if c < step), {"jump": step}
    return max(held), {}


def best_loss(view) -> tuple[int, dict]:
    run, losses = ns.open(view.path), {}
    xy = tuple(torch.cat(t) for t in zip(*view.batches, strict=True))
    for c in run.snapshots():
        view.model.load_state_dict(run.snapshot_model_state(c))
        v = loss_on(view.model, xy)
        losses[c] = 1e9 if v is None else v
    return min(losses, key=lambda c: (losses[c], -c)), {}


def ours(view, which: str = "check") -> tuple[int, dict]:
    from neuralsurgeon.snapshots import check_snapshots

    sees = {} if which == "files-only" else {"model": view.model, "batches": view.batches, "loss_fn": view.loss}
    report = check_snapshots(view.path, **sees).to_dict()
    chosen = report["go_back_to"] if which != "simple-check" else report["before_break"]
    notes = {k: report[k] for k in ("advice", "before_break", "break", "damage", "not_checked")}
    return (max(HELD) if chosen is None else chosen), notes


def programs() -> dict:
    mine = {w: (lambda v, w=w: ours(v, w)) for w in ("check", "simple-check", "files-only")}
    return {**mine, "detectors": detectors, "newest": newest, "jump": jump, "best-loss": best_loss}


def kinds() -> dict:
    from ckp2_faults import BUILD, GATE
    from ckp2_new_faults import NEW

    return {f.name: f for f in (*BUILD, *GATE, *NEW)}


def finite(v):
    """JSON has no inf and no NaN."""
    if isinstance(v, dict):
        return {str(k): finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [finite(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def main() -> None:
    _, _, out, seeds, *cases = sys.argv
    out, seeds = Path(out), json.loads(Path(seeds).read_text())
    assert END > R > EVERY
    for name in cases:
        to = out / "raw" / f"{name}.json.gz"
        if to.exists():
            continue
        kind, family, i = name.rsplit("-", 2)
        assert family in FAMILIES
        world = fit_world(family, seeds[name])
        fault = None if kind == "healthy" else kinds()[kind]
        strength = fault and fault.strengths[int(i) % 3]
        with tempfile.TemporaryDirectory() as folder:
            case = Case(world, Path(folder), fault, strength)
            case.measure()
            choices = {}
            for p, f in programs().items():
                snapshot, notes = f(View(case))
                choices[p] = {"snapshot": snapshot, "lost": case.lost(snapshot), "notes": finite(copy.deepcopy(notes))}
        line = {
            "case": name,
            "kind": kind,
            "family": family,
            "strength": strength,
            "seed": world.seed,
            "worlds_drawn": world.attempt + 1,
            "settings": world.cfg,
            "begin": case.begin,
            "newest_clean": case.clean,
            "undisturbed": world.clean,
            "undisturbed_digests": world.digests,
            "digests": case.digests,
            "branches": case.branches,
            "lost": {c: case.lost(c) for c in case.branches},
            "choices": choices,
        }
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(gzip.compress(json.dumps(line, allow_nan=False).encode(), mtime=0))
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()

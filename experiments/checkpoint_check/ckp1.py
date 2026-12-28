"""CKP-1: cases, and what going back to each checkpoint costs (CKP1_REGISTRATION.md).

    python ckp1.py run OUT SEEDS.json CASE [CASE ...]   # writes OUT/raw/CASE.json.gz

A case is named KIND-NUMBER; kind `healthy` has no fault. SEEDS.json: {CASE: seed}. The
number modulo 3 picks the strength.
"""

from __future__ import annotations

import copy
import gzip
import json
import random
import sys
from pathlib import Path

from ckp1_faults import BUILD, GATE
from ckp1_world import END, EVERY, HELD, R, World, digest, fit_world, loss_on, new_run, state

RIVALS = ("newest", "jump", "best-loss")  # "jump-4" is only reported


class Case:
    def __init__(self, world: World, fault=None, strength=None):
        self.world, self.fault, self.strength = world, fault, strength
        self.begin = random.Random(f"ckp1|{world.seed}|begin").randrange(701, 1451) if fault else None
        self.held, self.digests, self.record = world.held, world.digests, world.record
        self.branches: dict = {}
        if fault is None:
            self.clean = R
            return
        self.clean = self.begin // 100 * 100  # the newest checkpoint from before the fault
        self.held = {c: world.held[c] for c in HELD if c <= self.clean}
        self.digests = {c: world.digests[c] for c in self.held}
        self.record = world.record[: self.clean]
        model, opt = new_run(world.cfg, world.seed)
        model.load_state_dict(self.held[self.clean][0])
        opt.load_state_dict(copy.deepcopy(self.held[self.clean][1]))
        for step in range(self.clean, R + 1):
            if step in HELD and step > self.clean:
                self.held[step], self.digests[step] = state(model, opt), digest(model, opt)
            if step < R:
                acts = self.begin <= step < self.begin + fault.length
                world.step(model, opt, step, 0, self.record, (fault, strength) if acts else None)

    def measure(self) -> None:
        """Go on from every checkpoint from the newest clean one up to the newest."""
        for c in range(self.clean, R + 1, 100):
            self.branches[c] = self.world.go_on(self.held[c], c)

    def lost(self, checkpoint: int) -> int | None:
        """An older checkpoint than the newest clean one costs 100 steps more for each step back."""
        c = max(checkpoint, self.clean)
        n = self.world.lost(self.branches[c])
        return None if n is None else n + c - checkpoint


class View:
    """All that a choosing program gets (section 4)."""

    def __init__(self, case: Case):
        self.record = [list(z) for z in case.record]
        self.held = copy.deepcopy(case.held)
        self.settings = {k: v for k, v in case.world.cfg.items()}
        self.exam = tuple(t.clone() for t in case.world.exam)


def newest(view) -> tuple[int, dict]:
    return max(view.held), {}


JUMP = 7.5  # spreads; best in practice together with 4, which takes half of the healthy runs for sick


def jump(view, spreads: float | None = None) -> tuple[int, dict]:
    """The newest checkpoint before the first jump of the training loss after step 600."""
    loss = [z[0] for z in view.record]
    for step in range(600, len(loss)):
        before = loss[step - 100 : step]
        mean = sum(before) / 100
        spread = (sum((v - mean) ** 2 for v in before) / 100) ** 0.5
        if not loss[step] <= mean + (spreads or JUMP) * spread:
            return max(c for c in view.held if c <= step), {"jump": step}
    return max(view.held), {}


def best_loss(view) -> tuple[int, dict]:
    from ckp1_world import network

    net, losses = network(view.settings), {}
    for c, (weights, _) in view.held.items():
        net.load_state_dict(weights)
        v = loss_on(net, view.exam)
        losses[c] = 1e9 if v is None else v
    return min(losses, key=lambda c: (losses[c], -c)), {}


def programs() -> dict:
    from ckp1_check import check

    return {"check": check, "newest": newest, "jump": jump, "best-loss": best_loss, "jump-4": lambda v: jump(v, 4)}


def kinds() -> dict:
    from ckp1_new_faults import NEW

    return {f.name: f for f in (*BUILD, *GATE, *NEW)}


def main() -> None:
    _, _, out, seeds, *cases = sys.argv
    out, seeds = Path(out), json.loads(Path(seeds).read_text())
    for name in cases:
        to = out / "raw" / f"{name}.json.gz"
        if to.exists():
            continue
        kind, number = name.rsplit("-", 1)
        world = fit_world(seeds[name])
        fault = None if kind == "healthy" else kinds()[kind]
        strength = fault and fault.strengths[int(number) % 3]
        case = Case(world, fault, strength)
        case.measure()
        choices = {}
        for p, f in programs().items():
            checkpoint, notes = f(View(case))
            choices[p] = {"checkpoint": checkpoint, "lost": case.lost(checkpoint), "notes": notes}
        line = {
            "case": name,
            "kind": kind,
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
        assert END > R > EVERY
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(gzip.compress(json.dumps(line, allow_nan=False).encode(), mtime=0))
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()

"""ANR-2: cases, the ten responses, and the systems that choose (ANR2_REGISTRATION.md).

    python anr2.py run OUT WHAT SEED [SEED ...]   # WHAT: known, new or healthy

The run up to step R is computed once for each case; each response goes on from there. A
response stops when it has recovered: what comes later cannot change its lost steps.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from anr1 import END, EVERY, IN_PLACE, RELUS, T, batch, digest, student, teacher
from anr2_faults import KNOWN, Fault

import neuralsurgeon as ns

LR, TEACHER = 3e-4, 64  # as in ANR-1, amendment 1
RESPONSES = ("nothing", "back", "back-far", "back-new", "restart", *IN_PLACE[1:])
FORMS = {"early": 15, "late": 350}  # steps between the beginning of the fault and R
TRY_UP_TO = 200


def examples(seed: int, n: int):
    x = torch.randn(n, 8, generator=torch.Generator().manual_seed(seed))
    return x, teacher(TEACHER)(x).argmax(1)


def loss_on(model, xy) -> float | None:
    with torch.no_grad():
        v = F.cross_entropy(model(xy[0]), xy[1]).item()
    return v if math.isfinite(v) else None


def decision_step(seed: int, name: str, form: str) -> int:
    """R: 900 to 1,199, at least 15 steps after a checkpoint, so that an early fault begins after it."""
    r = random.Random(f"anr2|{seed}|{name}|{form}")
    return 100 * r.randrange(9, 12) + r.randrange(15, 100)


def new_run(seed: int):
    model = student(seed)
    return model, torch.optim.Adam(model.parameters(), lr=LR)


def state(model, opt) -> tuple:
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())


class Case:
    """One run up to R, and what each response makes of it."""

    def __init__(self, seed: int, fault: Fault | None, strength, form: str, world: World):
        self.seed, self.fault, self.strength, self.form, self.world = seed, fault, strength, form, world
        self.R = decision_step(seed, fault.name if fault else "healthy", form)
        self.begin = self.R - FORMS[form] if fault else None
        self.held: dict = {}
        self.digests: dict = {}
        self.record: list = []  # loss, size of the gradient, learning rate, average and spread of the inputs
        self.branches: dict = {}
        model, opt = new_run(seed)
        for step in range(self.R):
            if step % 100 == 0 and step > self.R - 300:
                self.held[step] = state(model, opt)
                self.digests[step] = digest(model, opt)
            self.step(model, opt, step, 0, LR, self.record, prefix=True)
        self.now = state(model, opt)

    def hit(self, step: int, stream: int, prefix: bool) -> bool:
        f = self.fault
        if f is None or not self.begin <= step < self.begin + f.length:
            return False
        return stream == 0 if f.of_the_data else prefix

    def step(self, model, opt, step, stream, lr, record=None, prefix=False) -> None:
        x, y = batch(self.world.teach, self.seed, stream, step)
        hit = self.hit(step, stream, prefix)
        if hit:
            text = f"anr2|{self.seed}|{self.fault.name}|{step}"
            g = torch.Generator().manual_seed(int(hashlib.sha256(text.encode()).hexdigest()[:15], 16))
            with torch.no_grad():
                x, y = self.fault.batch(x, y, self.strength, g)
                if not self.fault.of_the_data:
                    lr = self.fault.before(model, opt, lr, self.strength, g)
        for group in opt.param_groups:
            group["lr"] = lr
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        if hit and not self.fault.of_the_data:
            with torch.no_grad():
                self.fault.gradients(model, self.strength, g)
        if record is not None:
            size = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters()))
            record.append([loss.item(), size, lr, x.mean().item(), x.std().item()])
        opt.step()

    def branch(self, response: str) -> dict:
        """losses: [steps executed, step of the model, validation loss]; exam: after 20, 40 ... steps."""
        if response not in self.branches:
            self.branches[response] = self._branch(response)
        return self.branches[response]

    def _branch(self, response: str) -> dict:
        world, R = self.world, self.R
        if response == "restart":
            losses = [[R + n, n, v] for n, _, v in world.restart["losses"] if R + n <= END]
            return {"losses": losses[: self.stop(losses)], "exam": world.restart["exam"]}
        model, opt = new_run(self.seed)
        step, stream, start = R, 0, self.now
        if response.startswith("back"):
            step = min(self.held) if response == "back-far" else max(self.held)
            stream, start = int(response == "back-new"), self.held[step]
        model.load_state_dict(start[0])
        opt.load_state_dict(copy.deepcopy(start[1]))
        if response in ("reset", "repair", "repair-cut"):
            opt.state.clear()
        cut = 100 if response in ("lr-cut", "repair-cut") else 0
        losses, exam, units, first = [], [], None, 0
        if response in ("reinit", "repair", "repair-cut"):  # one recorded step: units silent in its batch start anew
            torch.manual_seed(self.seed)
            with tempfile.TemporaryDirectory() as tmp:
                with ns.inspect(model, opt, run="r", runs_dir=tmp, analyze=False, verbose=False) as s:
                    asked = [s.surgeon.apply({"op": "reinit_dead", "module": m}) for m in RELUS]
                    self.step(model, opt, step, stream, LR * (0.1 if cut else 1))
                events = [json.loads(z) for z in Path(s.path, "events.jsonl").read_text().splitlines()]
            done = [e for e in events if e.get("op") == "reinit_apply"]
            units = [e.get("count") if e["ok"] else None for e in done]
            assert len(done) == 3 and all(a["ok"] for a in asked), (self.seed, response, events)
            first, step = 1, step + 1
        for n in range(first, END - R + 1):  # n steps have been executed since R
            if step % EVERY == 0 and n:
                losses.append([R + n, step, loss_on(model, world.val)])
                if world.recovered(losses, R):
                    break
            if n and n % 20 == 0 and n <= TRY_UP_TO:
                exam.append(loss_on(model, world.exam))
            if n == END - R:
                break
            self.step(model, opt, step, stream, LR * (0.1 if n < cut else 1))
            step += 1
        return {"losses": losses, "exam": exam, **({"units": units} if units else {})}

    def stop(self, losses: list) -> int:
        for i in range(5, len(losses) + 1):
            if self.world.recovered(losses[:i], self.R):
                return i
        return len(losses)

    def lost(self, response: str) -> int | None:
        losses = self.branch(response)["losses"]
        n = losses[-1][0] - self.world.needed(self.R) if self.world.recovered(losses, self.R) else None
        return n


class World:
    """What all cases of one seed share: the undisturbed run and the restart."""

    def __init__(self, seed: int):
        torch.set_num_threads(1)
        self.seed, self.teach = seed, teacher(TEACHER)
        self.val, self.exam = examples(54321, 8192), examples(98765, 2048)
        self.clean, self.digests = [], {}
        self.restart = {"losses": [], "exam": []}
        for stream, end in ((0, T), (1, END - 900)):
            model, opt = new_run(seed)
            for step in range(end + 1):
                if stream == 0 and step % 100 == 0:
                    self.digests[step] = digest(model, opt)
                if step and step % EVERY == 0:
                    (self.clean, self.restart["losses"])[stream].append([step, step, loss_on(model, self.val)])
                    if stream and step <= TRY_UP_TO:
                        self.restart["exam"].append(loss_on(model, self.exam))
                if step < end:
                    Case.step(self._plain(), model, opt, step, stream, LR)
        self.target = self.average(self.clean[-5:])

    def _plain(self):
        c = object.__new__(Case)
        c.world, c.seed, c.fault = self, self.seed, None
        return c

    @staticmethod
    def average(five: list) -> float:
        a, b, c, d, e = (x[2] for x in five)
        return (a + b + c + d + e) / 5

    def recovered(self, losses: list, R: int) -> bool:
        """Are the last five measurements, all after R, on average as good as the end of the undisturbed run?"""
        five = losses[-5:]
        return (
            len(five) == 5 and five[0][0] > R and None not in [x[2] for x in five] and self.average(five) <= self.target
        )

    def needed(self, R: int) -> int:
        after = [x for x in self.clean if x[0] > R]
        return next(after[i - 1][0] for i in range(5, len(after) + 1) if self.recovered(after[:i], R))


class View:
    """All that a choosing system gets (section 3). Trying a response costs its steps, unless it is chosen."""

    def __init__(self, case: Case):
        self.R, self.record = case.R, [list(z) for z in case.record]
        self.now, self.held = copy.deepcopy(case.now), copy.deepcopy(case.held)
        self.exam = case.world.exam
        self.tried: dict = {}
        self.__branch = case.branch

    def try_out(self, response: str, steps: int) -> list:
        """The losses on the examination examples after 20, 40, ... `steps` steps."""
        assert steps % 20 == 0 and 0 < steps <= TRY_UP_TO
        self.tried[response] = max(steps, self.tried.get(response, 0))
        return self.__branch(response)["exam"][: steps // 20]


def decide(case: Case, systems: dict) -> dict:
    out = {}
    for name, system in systems.items():
        view = View(case)
        response, notes = system(view)
        wasted = sum(n for r, n in view.tried.items() if r != response)
        n = case.lost(response)
        limit = END - case.world.needed(case.R)
        total = None if n is None or n + wasted > limit else n + wasted
        out[name] = {"response": response, "tried": view.tried, "wasted": wasted, "lost": total, "notes": notes}
    return out


def line(case: Case, systems: dict, all_ten: bool) -> dict:
    if all_ten:
        for r in RESPONSES:
            case.branch(r)
    choices = decide(case, systems)
    return {
        "seed": case.seed,
        "kind": case.fault.name if case.fault else "healthy",
        "strength": case.strength,
        "form": case.form,
        "R": case.R,
        "of_the_data": bool(case.fault and case.fault.of_the_data),
        "digests": case.digests,
        "branches": case.branches,
        "lost": {r: case.lost(r) for r in case.branches},
        "choices": choices,
    }


def main() -> None:
    from anr2_systems import SYSTEMS

    _, _, out, what, *seeds = sys.argv
    out = Path(out)
    if what == "new":
        from anr2_new_faults import NEW

        strengths = json.loads((out / "strengths.json").read_text())
        faults = [(f, strengths[f.name]) for f in NEW if f.name in strengths]
    else:
        faults = [(f, f.strengths[0]) for f in KNOWN]
    for seed in map(int, seeds):
        to = out / "raw" / what / f"{seed}.jsonl.gz"
        if to.exists():
            continue
        world = World(seed)
        lines = [{"seed": seed, "undisturbed": world.clean, "digests": world.digests}]
        if what == "healthy":
            lines.append(line(Case(seed, None, None, "early", world), SYSTEMS, all_ten=False))
        else:
            lines += [line(Case(seed, f, z, form, world), SYSTEMS, all_ten=True) for f, z in faults for form in FORMS]
        to.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(x, allow_nan=False) + "\n" for x in lines)
        to.write_bytes(gzip.compress(text.encode(), mtime=0))
        print(what, seed, "done", flush=True)


if __name__ == "__main__":
    main()

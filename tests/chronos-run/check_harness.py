#!/usr/bin/env python3
"""Checks the harness itself (see README.md).

    check_harness.py BUILD OUT [--jobs N]

1. Each fault of the known scenarios is placed one step too early, one step too late, and on the wrong side of its step,
   and a few do nothing or are cut short. The harness must not count such a run.
2. A kill after a step comes when all of the step is done, also of a step that is more than one call.
3. The evidence for each fault is altered, one thing at a time. witness.py must say which.
4. What a good run left is altered, one thing at a time. The check that is about it must fail, and did not before.

Whether the results are the known ones is not asked here, but by `harness.py --known`.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks
import harness
import witness
from coordinator import EPOCH, Coordinator, Thread


def misplaced(fault, kind, when, step, number):
    """A coordinator that places one fault somewhere else, and says that it did as it was told."""

    class Misplaced(Coordinator):
        def names(self, s, moment, here):
            if (s["number_of"], s["kind"]) != (fault, kind):
                return super().names(s, moment, here)
            return moment == when and here == (step, number)

    return Misplaced


class NoRoomEver(Coordinator):
    """The disk never gets full."""

    def set_full(self, full):
        pass


class FullForLonger(Coordinator):
    def set_full(self, full):
        if full:
            super().set_full(True)


class StopsAtOnce(Coordinator):
    """Takes a step for done at the first call within it."""

    def is_over(self, thread):
        return True


class ShortPause(Coordinator):
    def push(self, due, what):
        super().push(min(due, self.now + 1) if isinstance(what, Thread) else due, what)


class ReadsWrongly(Coordinator):
    """Takes the opening of a file for the writing of it."""

    def meaning(self, p, words):
        here = super().meaning(p, words)
        if here and here[0].startswith(("open-", "write-")):
            call, name = here[0].split("-", 1)
            return ({"open": "write", "write": "open"}[call] + "-" + name, here[1])
        return here


WRONG = {
    "found": (
        (NoRoomEver, "t3-gap", "did not say so"),
        (FullForLonger, "t3-gap", "did not say so"),
        (ShortPause, "queue-too-long", "went on at tick"),
        (ShortPause, "n8-same-adapter", "went on at tick"),
        (ReadsWrongly, "t3-gap", "the thread was at"),
        (ReadsWrongly, "n1-record-cut-short", "the thread was at"),
    ),
    "repaired": (),
    "settled": ((ShortPause, "n5-read-in-between", "went on at tick"),),
}


def beat(run):
    """Whether the last heartbeat is of the tick of the kill."""
    live = json.loads((run.world / "runs" / "r" / "control" / "live.json").read_text())
    return live["time"] == EPOCH + run.coordinator.struck[0]["tick"]


# Steps that are more than one call: the number to stop at, and what has to be there when it is done.
MORE_THAN_ONE_CALL = {
    "claim-dir": (None, lambda run: (run.world / "runs" / "r").is_dir()),
    "append-event": (0, lambda run: '"step": 0' in (run.world / "runs" / "r" / "events.jsonl").read_text()),
    "optimizer-step": (2, beat),  # nothing is due for the writing thread here
}


# ---------------------------------------------------------------- the evidence for a fault


def tampered(run):
    """What the evidence for each fault of a good run looks like with one thing altered, and what witness.py has to say.
    Everything is changed that the fault has: a kill has other evidence than a pause."""
    faults, steps, log = run.scenario["faults"], run.coordinator.steps, run.watcher.log
    struck, commands = run.coordinator.struck, run.watcher.commands
    status = {n: p.status for n, p in commands.items()}
    good = {"faults": faults, "struck": struck, "status": status, "steps": steps, "log": log}

    def one(i, says, what, **changes):
        s = struck[i]
        about = f"{s['kind']} {s['when']} {s['step']} {s['number']}"
        return about, what, dict(good, **changes), f"fault {s['fault']} (", says

    for i, s in enumerate(struck):
        fault = faults[s["fault"] - 1]

        def strike(i=i, s=s, **what):
            return [*struck[:i], dict(s, **what), *struck[i + 1 :]]

        def for_fault(s=s, fault=fault, **what):
            return [*faults[: s["fault"] - 1], dict(fault, **what), *faults[s["fault"] :]]

        before = s["when"] == "before"
        words = "asks" if before else "asked"
        yield one(i, "the thread was at", "words", struck=strike(**{words: ["step", "elsewhere", "1"]}))
        yield one(i, "is due at tick", "due later", faults=for_fault(at=s["tick"] + 1))
        if s["kind"] != "room" and s["done"] > (not before) and not any(x["fault"] < s["fault"] for x in struck):
            sooner = [(steps[0][0], s["node"], s["thread"], s["command"], s["step"], s["number"]), *steps[1:]]
            yield one(i, "at this step at tick", "came before", faults=for_fault(at=0), steps=sooner)
        if s["kind"] == "room":
            full = next(x["done"] for x in struck if x["fault"] == s["fault"] and x["kind"] == "full")
            again = (steps[full + 1][0], s["node"], s["thread"], s["command"], s["step"], s["number"])
            twice = [*steps[: full + 1], again, *steps[full + 2 :]]
            yield one(i, "at this step at tick", "came before", steps=twice)
        if s["step"] in witness.REACHED:
            last = s["starts_at"] - 1 if s["last_trained"] is None else s["last_trained"]
            yield one(i, "the loop had done", "loop", struck=strike(last_trained=last + 1))
        if s["kind"] == "kill":
            yield one(i, "the process ended with", "status", status=status | {s["command"]: 0})
            more = [*log, (s["command"], 1, "open", "runs/r/x", "", 0)]
            yield one(i, "the process went on", "later calls", log=more)
        file = witness.file_of(s["step"])
        pattern = None
        if file:
            pattern = witness.named(witness.FILES[file[1]] + witness.TEMPORARY, s["number"])
            done = ["open", "write", "rename"].index(file[0]) + (not before)
            kinds, says = ("open", "write", "rename"), "the last thing it did"
        elif s["step"] in witness.CALLS and not before:
            call, name = witness.CALLS[s["step"]]
            pattern, kinds, says, done = witness.named(name, s["number"]), (call,), f"no {call} was done", 1
        if pattern:
            calls = [n for n, x in enumerate(log[: s["calls"]]) if x[2] in kinds and pattern.fullmatch(x[3])]
            mine = [n for n in calls if log[n][0] == s["command"] and not log[n][5]]
            if done:
                n = mine[-1]
                failed = [*log[:n], (*log[n][:5], 5), *log[n + 1 :]]
                yield one(i, says, "call failed", log=failed)
        if file and all(log[n][0] == s["command"] for n in calls):
            wrong, says = {
                0: ({"a.tmp": [0, False]}, "there is a temporary"),
                1: ({"a.tmp": [7, False]}, "there is no empty temporary"),
                2: ({"a.tmp": [7, False]}, "there is no complete temporary"),
                3: ({"a": [7, False]}, "is not there under its name"),
            }[done]
            yield one(i, says, "disk", struck=strike(disk=wrong))
        if s["step"] == "append-event" and not before:
            yield one(i, "is not the last in events.jsonl", "disk", struck=strike(disk={}))
        if not before and s["asked"][0] == "step":
            within = ["write", "runs/r/events.jsonl", ""]
            yield one(i, "the step was not over", "within the step", struck=strike(asks=within))


# How many cases that makes. With fewer, something is missing in the tables of witness.py.
CASES = {"found": 96, "repaired": 20, "settled": 45}


def judged(faults, struck, status, steps, log):
    commands = {n: SimpleNamespace(status=x) for n, x in status.items()}
    return witness.doubts(faults, struck, commands, steps, log)


# ---------------------------------------------------------------- alterations


def the(w, pattern):
    return max(w.world.glob(pattern))


def cut(pattern):
    def do(w, p):
        path = the(w, pattern)
        os.truncate(path, path.stat().st_size // 2)

    return do


def without(pattern):
    return lambda w, p: the(w, pattern).unlink()


def trained(**what):
    """Alters what the loop said of its last step."""

    def do(w, p):
        p.notes[-1].update(what)

    return do


def other_weights(w, p):
    next(n for n in p.notes if "loaded" in n)["weights"] = "0" * 16


def no_warnings(w, p):
    next(n for n in p.notes if "warnings" in n)["warnings"] = []


def a_warning(w, p):
    next(n for n in p.notes if "warnings" in n)["warnings"] = ["snapshot 9 has no saved scheduler/scaler state"]


def unseen(w, p):
    for steps in w.seen[p.number].values():
        steps.discard(max(steps, default=None))


def joins(w, p):
    p.dir = "r"


def same_version(w, p):
    path = next(f for f in (w.registry / "adapters").glob("*.json") if json.loads(f.read_text())["version"] == 2)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), version=1)))


# (scenario, command, after which of its steps, what is altered before the harness looks, the check)
ALTERED = (
    ("control-resume-between-changes", 2, "rename-snapshot", cut("runs/again/snapshots/step-*.pt"), "n1"),
    ("control-resume-between-changes", 2, "rename-stats", cut("runs/again/stats/*.parquet"), "n1"),
    ("control-one-after-the-other", 2, "rename-final-meta", cut("runs/r-2/meta.json"), "n1"),
    ("control-resume-between-changes", 2, "optimizer-step", trained(rate=(0.5).hex()), "n2"),
    ("control-resume-between-changes", 2, "optimizer-step", trained(random="0" * 16), "n2"),
    ("control-resume-between-changes", 2, "optimizer-step", trained(weights="0" * 16), "n2"),
    ("control-resume-between-changes", 2, "load-state", other_weights, "n2"),
    ("fallback-without-state", 2, "load-state", no_warnings, "n3"),
    ("control-resume-between-changes", 2, "load-state", a_warning, "n3"),
    ("control-one-after-the-other", 2, "join", without("runs/r-2/stats/part-*.parquet"), "n4"),
    ("control-one-after-the-other", 2, "join", without("runs/r-2/scalars/part-*.parquet"), "n4"),
    ("control-one-after-the-other", 2, "analyze", unseen, "n5"),
    ("control-two-names", 2, "make-dir claim-dir", joins, "n6"),
    ("control-register-in-turn", 2, "rename-record", same_version, "n7"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapters/*.json"), "n7"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapter_files/*/*.safetensors"), "n8"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapter_files/*/neuralsurgeon.json"), "n8"),
)


def altering(command, steps, alter):
    """A watcher that finds one thing altered, once."""

    class Altering(checks.Watcher):
        done = False

        def follow(self, p):
            did = {t.last[0] for t in (p.main, p.writer) if t and t.last}
            if not self.done and p.number == command and did & set(steps.split()):
                self.done = True
                alter(self, p)  # if there is nothing to alter this raises, and the check stops
            super().follow(p)

    return Altering


# ---------------------------------------------------------------- the runs


class Checker:
    def __init__(self, build, out, jobs):
        self.build, self.out = build, out
        self.pool, self.lock = concurrent.futures.ThreadPoolExecutor(jobs), threading.Lock()
        revision = harness.revision_of(build)
        self.version = harness.PINS[revision]
        self.scenarios = {f.stem: harness.load(f) for f in sorted((harness.HERE / "scenarios").glob("*.json"))}
        self.good = {}  # name -> its run with nothing changed
        self.own = [n for n, s in self.scenarios.items() if revision.startswith(s["pin"])]

    def run(self, *args, **parts):
        return self.pool.submit(self.one, *args, **parts).result()

    def one(self, name, label, coordinator=Coordinator, watcher=checks.Watcher, faults=None):
        """The run's doubts, the checks that failed, and the run."""
        scenario = self.scenarios[name]
        if faults:
            scenario = dict(scenario, faults=faults)
        run = harness.Run(self.build, scenario, 1, self.out / label, parts=(coordinator, watcher))
        o = run.run()
        return o["volatile"]["inconclusive_because"], [k.split("-")[0] for k in o["volatile"]["violations"]], run

    def unchanged(self, name):
        with self.lock:
            if name not in self.good:
                self.good[name] = self.pool.submit(self.one, name, f"good-{name}")
        return self.good[name].result()

    def places(self, name):
        """The step before and the step after that of each fault, by the thread that was struck; and the other side."""
        doubts, _, run = self.unchanged(name)
        if doubts:
            return [(name, None, doubts)]
        out = []
        for s in run.coordinator.struck:
            # The step itself is the first after the strike, or the last before it. A kill before a step leaves neither.
            mine = [(i, x) for i, x in enumerate(run.coordinator.steps) if (x[2], x[3]) == (s["thread"], s["command"])]
            this, when = (s["step"], s["number"]), s["when"]
            others = [(when, *x[4:]) for i, x in mine if i < s["done"] and x[4:] != this][-1:]
            others += [(when, *x[4:]) for i, x in mine if i >= s["done"] and x[4:] != this][:1]
            if s["kind"] == "kill":
                others.append(({"before": "after", "after": "before"}[when], *this))
            out += [(name, s, other) for other in others]
        return out

    def misplaced(self, name, strike, other):
        if strike is None:
            return False, f"misplaced: {name}: the good run did not count: {other}"
        label = f"misplaced-{name}-{strike['fault']}-{strike['kind']}-{'-'.join(map(str, other))}"
        doubts, *_ = self.run(name, label, misplaced(strike["fault"], strike["kind"], *other))
        about = [
            d for d in doubts if d.startswith((f"fault {strike['fault']} (", f"the disk of fault {strike['fault']} "))
        ]
        said = f"{strike['kind']} {strike['when']} {strike['step']} {strike['number']}"
        text = f"misplaced: {name}: {said}, struck {' '.join(map(str, other))}: {'; '.join(about) or 'NOT NOTICED'}"
        return bool(about), text

    def evidence(self, name):
        """All that `tampered` alters, one after the other. No process is needed for it."""
        doubts, _, run = self.unchanged(name)
        if doubts:
            return [(False, f"evidence: {name}: the good run did not count: {doubts}")]
        out = []
        for about, what, altered, starts, says in tampered(run):
            found = judged(**altered)
            good = any(d.startswith(starts) and says in d for d in found)
            out.append((good, f"evidence: {name}: {about}, {what}: {'; '.join(found) or 'NOT NOTICED'}"))
        return out

    def whole_steps(self, step):
        number, is_done = MORE_THAN_ONE_CALL[step]
        fault = {"at": 1, "kind": "kill", "node": "n1", "after": step} | ({} if number is None else {"number": number})
        doubts, _, run = self.run("control-one-after-the-other", f"after-{step}", faults=[fault])
        good = not doubts and is_done(run)
        out = [
            (
                good,
                f"whole step: kill after {step}: {'; '.join(doubts) or ('all of it was done' if good else 'NOT DONE')}",
            )
        ]
        if not doubts:
            for about, what, altered, starts, says in tampered(run):
                found = judged(**altered)
                good = any(d.startswith(starts) and says in d for d in found)
                out.append((good, f"evidence: {about}, {what}: {'; '.join(found) or 'NOT NOTICED'}"))
        doubts, *_ = self.run("control-one-after-the-other", f"in-{step}", StopsAtOnce, faults=[fault])
        good = any(d.startswith(f"fault 1 (kill after {step}") for d in doubts)
        return [*out, (good, f"wrong: StopsAtOnce at {step}: {'; '.join(doubts) or 'NOT NOTICED'}")]

    def wrong(self, coordinator, name, why):
        doubts, *_ = self.run(name, f"wrong-{coordinator.__name__}-{name}", coordinator)
        good = any(why in d for d in doubts)
        return good, f"wrong: {coordinator.__name__} in {name}: {'; '.join(doubts) or 'NOT NOTICED'}"

    def altered(self, number, name, command, steps, alter, check):
        doubts, before, _ = self.unchanged(name)
        if doubts or check in before:
            return False, f"altered: {name}: the unaltered run is no good: {doubts} {before}"
        _, failed, _ = self.run(name, f"altered-{number}-{name}", watcher=altering(command, steps, alter))
        return check in failed, f"altered: {name} at {steps}, for {check}: fails {' '.join(failed) or 'NOTHING'}"

    def differs(self):
        """A training that is not that of the reference, although nothing interrupted it, is no evidence at all."""
        doubts, *_ = self.run(
            "control-two-names", "differs", watcher=altering(2, "optimizer-step", trained(weights="0"))
        )
        good = any("never interrupted" in d for d in doubts)
        return good, f"altered: a training that was never interrupted: {'; '.join(doubts) or 'NOT NOTICED'}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = parser.parse_args()
    a.out.mkdir(parents=True)
    c = Checker(a.build.resolve(), a.out.resolve(), a.jobs)
    bad = total = 0
    faulty = [n for n in c.own if c.scenarios[n]["faults"]]
    several = [s for s in MORE_THAN_ONE_CALL if s != "claim-dir" or c.version != "found"]
    if c.version == "found":
        several.remove("optimizer-step")  # as its model has no heartbeat, there is no more to it than one note
    # These threads wait for the runs, of which c.pool does a.jobs at a time.
    with concurrent.futures.ThreadPoolExecutor(100) as pool:
        places = [pool.submit(c.places, n) for n in faulty]
        jobs = [pool.submit(c.wrong, *w) for w in WRONG[c.version]]
        jobs += [pool.submit(c.altered, i, *x) for i, x in enumerate(ALTERED, 1)] + [pool.submit(c.differs)]
        jobs += [pool.submit(c.whole_steps, x) for x in several] + [pool.submit(c.evidence, n) for n in faulty]
        jobs += [pool.submit(c.misplaced, *x) for p in places for x in p.result()]
        cases = 0
        for job in jobs:
            result = job.result()
            for good, text in result if isinstance(result, list) else [result]:
                cases += text.startswith("evidence: ")
                total += 1
                bad += not good
                print("ok  " if good else "BAD ", text, flush=True)
        total, good = total + 1, cases == CASES[c.version]
        bad += not good
        print("ok  " if good else "BAD ", f"{cases} pieces of evidence were altered, of {CASES[c.version]}")
    print(f"{total - bad} of {total} as they should be")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

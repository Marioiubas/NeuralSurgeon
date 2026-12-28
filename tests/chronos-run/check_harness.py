#!/usr/bin/env python3
"""Checks the harness itself (see README.md).

    check_harness.py BUILD OUT [--jobs N]

1. The known results at this commit come out as they are known.
2. Each fault of the known scenarios is placed one step too early and one step too late, and a few do nothing or are cut
   short. The harness must not count such a run.
3. What a good run left is altered, one thing at a time. The check that is about it must fail, and did not before.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks
import harness
from coordinator import Coordinator, Thread

# What was known before this harness was written: T1 to T6 of Chronos's ADR-0073, and its EXP-0093 and EXP-0096.
KNOWN = {
    "found": {
        "t1-cosine": ("1:0 2:0 again:ok/20-39/lost-0/none r:ok/0-39/lost-0/none", "n2"),
        "t1-step": ("1:0 2:0 again:ok/21-39/lost-0/none r:ok/0-39/lost-0/none", "n2"),
        "t3-gap": ("1:0 2:passed r:ok/0-19,40-59/lost-0/none", "n4 n5"),
        "t3-hidden-fault": ("1:0 2:passed r:ok/0-19,40-59/lost-0/none", "n4 n5"),
        "t4-same-name": ("1:0 2:1 r:ok/5-19/lost-0/none", "n1 n4 n5 n6"),
        "t5-first-time": ("1:0 2:1 a@1=x", ""),
        "t5-digests-known": ("1:0 2:0 3:0 4:0 a@1=x a@1=y", "n7"),
        "t6-killed-before-the-last-batch": ("1:killed 2:inconclusive r:ok/-/lost-0/-", "n4"),
        "control-resume-no-scheduler": ("1:0 2:0 again:ok/20-39/lost-0/none r:ok/0-39/lost-0/none", ""),
        "control-fault-found": ("1:0 2:failed r:ok/0-59/lost-0/bad-step-25", ""),
        "control-register-in-turn": ("1:0 2:0 3:0 a@1=x a@2=y", ""),
    },
    "repaired": {
        "t1-cosine": ("1:0 2:0 again:ok/20-39/lost-0/none r:ok/0-39/lost-0/none", ""),
        "t3-gap": ("1:0 2:failed r:ok/0-19,40-59/lost-20/lost-records", ""),
        "t4-same-name": ("1:0 2:0 r:ok/0-19/lost-0/none r-2:ok/0-19/lost-0/none", ""),
        "t5-digests-known": ("1:0 2:0 3:0 4:0 a@1=x a@2=y", ""),
        "t6-killed-before-the-last-batch": ("1:killed 2:inconclusive r:ok/0-39/lost-0/-", ""),
    },
}
KNOWN["settled"] = KNOWN["repaired"]


def misplaced(fault, when, step, number):
    """A coordinator that places one fault somewhere else, and says that it did as it was told."""

    class Misplaced(Coordinator):
        def names(self, s, moment, here):
            if s["number_of"] != fault:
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
        revision = json.loads((build / "build.json").read_text())["revision"]
        self.version = harness.PINS[revision]
        self.scenarios = {
            f.stem: harness.load(f, revision) for f in sorted((harness.HERE / "scenarios").glob("*.json"))
        }
        self.good = {}  # name -> its run with nothing changed
        self.own = [n for n, s in self.scenarios.items() if revision.startswith(s["pin"])]

    def run(self, *args, **parts):
        return self.pool.submit(self.one, *args, **parts).result()

    def one(self, name, label, coordinator=Coordinator, watcher=checks.Watcher):
        """The run's doubts, its outcome, the checks that failed, and its record."""
        folder = self.out / label
        o = harness.Run(self.build, self.scenarios[name], 1, folder, parts=(coordinator, watcher)).run()
        failed = " ".join(k.split("-")[0] for k in o["volatile"]["violations"])
        record = json.loads((folder / "record.json").read_text())
        return o["volatile"]["inconclusive_because"], o["volatile"]["outcome_seen"], failed, record

    def unchanged(self, name):
        with self.lock:
            if name not in self.good:
                self.good[name] = self.pool.submit(self.one, name, f"good-{name}")
        return self.good[name].result()

    def known(self, name):
        want = KNOWN[self.version][name]
        doubts, outcome, failed, _ = self.unchanged(name)
        good = not doubts and (outcome, failed) == want
        return good, f"known: {name}: {outcome} fails: {failed or '-'}" + ("" if good else f"; known is {want}")

    def places(self, name):
        """The step before and the step after that of each fault, by the thread that was struck."""
        doubts, _, _, record = self.unchanged(name)
        if doubts:
            return [(name, None, doubts)]
        out = []
        for s in record["struck"]:
            if s["kind"] == "room":
                continue
            # The step itself is the first after the strike, or the last before it. A kill before a step leaves neither.
            steps = [x.split() for x in record["steps"]]
            mine = [(i, x) for i, x in enumerate(steps) if x[2:4] == [s["thread"], str(s["command"])]]
            this = [s["step"], str(s["number"])]
            others = [(x[4], int(x[5])) for i, x in mine if i < s["done"] and x[4:] != this][-1:]
            others += [(x[4], int(x[5])) for i, x in mine if i >= s["done"] and x[4:] != this][:1]
            out += [(name, s, other) for other in others]
        return out

    def misplaced(self, name, strike, other):
        if strike is None:
            return False, f"misplaced: {name}: the good run did not count: {other}"
        label = f"misplaced-{name}-{strike['fault']}-{other[0]}-{other[1]}"
        wrong = misplaced(strike["fault"], strike["when"], *other)
        doubts, *_ = self.run(name, label, wrong)
        about = [d for d in doubts if d.startswith(f"fault {strike['fault']} (")]
        said = f"{strike['kind']} {strike['when']} {strike['step']} {strike['number']}"
        return bool(
            about
        ), f"misplaced: {name}: {said}, struck at {other[0]} {other[1]}: {'; '.join(about) or 'NOT NOTICED'}"

    def wrong(self, coordinator, name, why):
        doubts, *_ = self.run(name, f"wrong-{coordinator.__name__}-{name}", coordinator)
        good = any(why in d for d in doubts)
        return good, f"wrong: {coordinator.__name__} in {name}: {'; '.join(doubts) or 'NOT NOTICED'}"

    def altered(self, number, name, command, steps, alter, check):
        doubts, _, before, _ = self.unchanged(name)
        if doubts or check in before.split():
            return False, f"altered: {name}: the unaltered run is no good: {doubts} {before}"
        *_, failed, _ = self.run(name, f"altered-{number}-{name}", watcher=altering(command, steps, alter))
        good = check in failed.split()
        return good, f"altered: {name} at {steps}, for {check}: fails {failed or 'NOTHING'}"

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
    with concurrent.futures.ThreadPoolExecutor(
        100
    ) as pool:  # they wait for the runs, of which c.pool does a.jobs at a time
        first = [pool.submit(c.known, n) for n in KNOWN[c.version]]
        places = [pool.submit(c.places, n) for n in c.own if c.scenarios[n]["faults"]]
        first += [pool.submit(c.wrong, *w) for w in WRONG[c.version]]
        first += [pool.submit(c.altered, i, *x) for i, x in enumerate(ALTERED, 1)] + [pool.submit(c.differs)]
        first += [pool.submit(c.misplaced, *x) for p in places for x in p.result()]
        for job in first:
            good, text = job.result()
            total += 1
            bad += not good
            print("ok  " if good else "BAD ", text, flush=True)
    print(f"{total - bad} of {total} as they should be")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

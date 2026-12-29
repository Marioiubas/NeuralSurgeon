#!/usr/bin/env python3
"""Checks the harness itself (see README.md).

    check_harness.py BUILD OUT [--jobs N]

1. Each fault of the known scenarios is placed one step too early, one step too late, and on the wrong side of its step,
   and a few do nothing or are cut short. The harness must not count such a run.
2. A kill after a step comes when all of the step is done, also of a step that is more than one call, of a write that
   finds no room, and of a removal that finds nothing.
3. The evidence for each fault is altered, one thing at a time. witness.py must say which.
4. What a good run left is altered, one thing at a time. The check that is about it must fail, and did not before.
5. NeuralSurgeon itself is altered, in a copy: it leaves out the last heartbeat of a run, or findings about a part. n5
   must fail. Or it does not listen to a `stop`: then the run must not count.
6. A resume is killed when it has chosen a snapshot and before it has opened one. n3 must be judged all the same.
7. A scenario that cannot happen is refused.

Whether the results are the known ones is not asked here, but by `harness.py --known`.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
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

    def meaning(self, p, words):
        here = super().meaning(p, words)
        return None if here == ("heartbeat", 1) and words[0] != "open" else here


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


class AnyHeartbeat(Coordinator):
    """Takes each heartbeat for the last one."""

    def meaning(self, p, words):
        here = super().meaning(p, words)
        return ("heartbeat", 1) if here is None and "/control/live.json" in words[1] else here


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
    "kept": (
        (ShortPause, "n5-slow-run-read-in-between", "went on at tick"),
        (AnyHeartbeat, "n5-slow-run-old-heartbeat", "not the last heartbeat"),
    ),
}


def beat(run, before=0):
    """Whether the last heartbeat says the tick of the kill, or one `before` it."""
    live = json.loads((run.world / "runs" / "r" / "control" / "live.json").read_text())
    return live["time"] == EPOCH + run.coordinator.struck[0]["tick"] - before


def last_beat(run):
    """The one while the run ends takes the time before it asks for its file, so within the step before."""
    return beat(run, before=1)


# Steps that are more than one call: the number to stop at, and what has to be there when it is done.
MORE_THAN_ONE_CALL = {
    "claim-dir": (None, lambda run: (run.world / "runs" / "r").is_dir()),
    "append-event": (0, lambda run: '"step": 0' in (run.world / "runs" / "r" / "events.jsonl").read_text()),
    "optimizer-step": (2, beat),  # nothing is due for the writing thread here
    "heartbeat": (None, last_beat),
}


# A kill after each of these writes, which finds no room; and one before the next file of the same kind.
NO_ROOM = (
    ("write-stats", 1, "after", "write-stats", 1),
    ("write-snapshot", 10, "after", "write-snapshot", 10),
    ("write-final-meta", 20, "after", "write-final-meta", 20),
    ("write-stats", 0, "before", "open-stats", 1),
)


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
        if s["step"] == "heartbeat":
            other = [(*x[:4], "x", x[5]) if x[4] == "join" else x for x in steps]
            yield one(i, "not the last heartbeat", "still writing", steps=other)
            other = [(*x[:3], x[3].replace("tensors", "x"), *x[4:]) for x in log]
            yield one(i, "not the last heartbeat", "no tensors", log=other)
        if s["step"] == "append-event" and not before:
            yield one(i, "is not the last in events.jsonl", "disk", struck=strike(disk={}))
        if not before and s["asked"][0] == "step":
            within = ["write", "runs/r/events.jsonl", ""]
            yield one(i, "the step was not over", "within the step", struck=strike(asks=within))


# How many cases that makes. With fewer, something is missing in the tables of witness.py.
CASES = {"found": 96, "repaired": 20, "settled": 45, "kept": 115}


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


def a_call_lost(w, p):
    """The rate is that after a Ctrl-C within the scheduler's last call before the snapshot. There was none."""
    folder = w.runs / p.args["from"] / "snapshots"
    state = checks.read_pt(folder / f"state-{w.start[p.number]:07d}.pt")["state"]["scheduler"]
    note = p.notes[-1]
    note["rate"] = w.reference["lost"][state["last_epoch"]][note["trained"]]


def other_weights(w, p):
    next(n for n in p.notes if "loaded" in n)["weights"] = "0" * 16


def no_warnings(w, p):
    next(n for n in p.notes if "warnings" in n)["warnings"] = []


def a_warning(w, p):
    next(n for n in p.notes if "warnings" in n)["warnings"] = ["snapshot 9 has no saved scheduler/scaler state"]


def silent(w, p):
    p.notes[:] = [n for n in p.notes if "warning" not in n]


def newest_is_complete(w, p):
    newest, _ = w.listed[p.number]
    w.listed[p.number] = newest, newest


def unseen(w, p):
    for steps in w.seen[p.number].values():
        steps.discard(max(steps, default=None))


def joins(w, p):
    p.dir = "r"


def fresh(w, p):
    w.beats["r"] = w.clock()


def later(w, p):
    """The last heartbeat before the end says another time when the harness looks. The analysis finds the real one."""
    if max(p.trained, default=0) < w.scenario["cluster"]["steps"] - 1:
        return False
    path = w.world / "runs/r/control/live.json"
    text = path.read_text()
    path.write_text(json.dumps(dict(json.loads(text), time=json.loads(text)["time"] + 60)))
    return lambda: path.write_text(text)


def looked_for_findings(w, p):
    """One more call in the log: it removed findings, and yet they are there."""
    with open(p.log, "a") as f:
        f.write("1\tunlink\truns/r/findings.json\t\t0\n")


def stays(w, p):
    """The last analysis of three saves what the first one found, about a part, and nobody was killed."""
    if p.analyses < 3:
        return False

    def do():
        (w.world / "runs/r/findings.json").write_text("[]")
        w.seen[2] = {1: {0, 1}}

    return do


def saved_later(w, p):
    w.late.add(2)


def no_last_beat(w, p):
    w.ending.discard(p.number)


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
    ("control-register-in-turn", 2, "rename-copy", without("home/registry/adapter_files/*/*.safetensors"), "n1"),
    ("control-register-in-turn", 2, "rename-copy", without("home/registry/adapter_files/*/neuralsurgeon.json"), "n1"),
    ("control-register-in-turn", 2, "rename-record", same_version, "n7"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapters/*.json"), "n7"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapter_files/*/*.safetensors"), "n8"),
    ("control-register-in-turn", 2, "rename-record", without("home/registry/adapter_files/*/neuralsurgeon.json"), "n8"),
)

# What is asked only since these commits.
ALTERED_SINCE = {
    # There t18-interrupt breaks n2 as it is.
    "settled": (("t13-too-short", 2, "load-state", no_warnings, "n2"),),
    "kept": (
        ("t18-interrupt", 2, "optimizer-step", trained(rate=(0.5).hex()), "n2"),
        ("t13-too-short", 2, "load-state", no_warnings, "n2"),
        ("t18-late-error", 2, "load-state", no_warnings, "n2"),
        # Findings about a part of a run that had a heartbeat are not the ones that FORMAT.md excuses.
        ("n5-slow-run-read-in-between", 2, "read-status", fresh, "n5"),
        ("n5-slow-run-analysis-killed", 2, "read-status", fresh, "n5"),
        ("n5-slow-run-killed", 2, "read-status", fresh, "n5"),
        ("n5-slow-run-analysis-killed", 1, "rename-meta", later, "n5"),
        ("n5-slow-run-analysis-killed", 2, "rename-findings", looked_for_findings, "n5"),
        ("n5-slow-run-read-in-between", 2, "rename-findings", stays, "n5"),
        # Not the one who had to remove them was killed.
        ("n5-slow-run-killed", 1, "rename-final-meta", saved_later, "n5"),
        ("n5-slow-run-analysis-killed", 1, "rename-tensors", no_last_beat, "n5"),
        ("t18-late-error-later", 2, "load-state", no_warnings, "n2"),
        # The first step with another rate still has the right weights.
        ("t18-interrupt", 2, "optimizer-step", trained(weights="0" * 16), "n2"),
        ("t18-late-error-later", 2, "optimizer-step", a_call_lost, "n2"),
    ),
}


# The writing thread stands still for longer than a heartbeat lasts, and the analysis looks when the run would have had
# its last one.
LOOKS_LATE = [
    {"at": 1, "kind": "pause", "node": "n1", "before": "rename-stats", "number": 2, "ticks": 40},
    {"at": 1, "kind": "pause", "node": "n2", "before": "read-status", "number": 1, "ticks": 19},
    {"at": 1, "kind": "pause", "node": "n2", "before": "rename-findings", "number": 1, "ticks": 30},
    {"at": 1, "kind": "kill", "node": "n2", "before": "remove-findings", "number": 3},
]


# As in n5-slow-run-killed, but the analysis looks at the run once more only when that has ended. Then it has to remove
# what it saved, and that the run was killed is no excuse.
SEES_THE_END = [
    {"at": 1, "kind": "pause", "node": "n1", "before": "open-stats", "number": 2, "ticks": 40},
    {"at": 1, "kind": "pause", "node": "n2", "before": "rename-findings", "number": 1, "ticks": 22},
    {"at": 1, "kind": "pause", "node": "n2", "before": "read-status", "number": 3, "ticks": 10},
    {"at": 1, "kind": "kill", "node": "n1", "before": "remove-findings", "number": 2},
]
NO_LAST_BEAT = (("recorder.py", "self.surgeon.heartbeat()  # the last one", "pass  # the last one"),)
LEAVES_THEM = (
    (
        "analysis.py",
        'if not partial or _status(path) == "running":\n            return out',
        "_status(path)\n        return out",
    ),
    ("cli.py", "if was_running and not running:", "if False:"),
)
DEAF = (("surgery.py", "if now - self._last_poll >= self.poll_interval:", "if False:"),)
# (name of the copy, what is changed in it, scenario, faults if they are others)
BROKEN = (
    ("no-last-beat", NO_LAST_BEAT, "n5-slow-run-analysis-killed", None),
    ("no-last-beat-looks-late", NO_LAST_BEAT, "n5-slow-run-analysis-killed", LOOKS_LATE),
    ("leaves-them", LEAVES_THEM, "n5-slow-run-killed", SEES_THE_END),
)


# The second training is killed when it has chosen a snapshot, before it has opened it.
CHOSEN = [
    {"at": 1, "kind": "kill", "node": "n1", "before": "open-state", "number": 10},
    {"at": 2, "kind": "kill", "node": "n1", "after": "list-snapshots", "number": 1},
]


def altering(command, steps, alter):
    """A watcher that finds one thing altered, once. `alter` may say that it is too early, with False, or give what
    makes it undone when the watcher has looked."""

    class Altering(checks.Watcher):
        done = False

        def follow(self, p):
            did = {t.last[0] for t in (p.main, p.writer) if t and t.last}
            undo = None
            if not self.done and p.number == command and did & set(steps.split()):
                undo = alter(self, p)  # if there is nothing to alter this raises, and the check stops
                self.done = undo is not False
            super().follow(p)
            if undo:
                undo()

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

    def one(self, name, label, coordinator=Coordinator, watcher=checks.Watcher, faults=None, build=None):
        """The run's doubts, the checks that failed, and the run."""
        scenario = self.scenarios[name]
        if faults:
            scenario = dict(scenario, faults=faults)
        run = harness.Run(build or self.build, scenario, 1, self.out / label, parts=(coordinator, watcher))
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

    def no_room(self, write, number, when, step, n):
        full = {"at": 1, "kind": "full", "node": "n1", "before": write, "number": number}
        kill = {"at": 1, "kind": "kill", "node": "n1", when: step, "number": n}
        label = f"no-room-{write}-{number}-{when}-{step}"
        doubts, _, run = self.run("control-one-after-the-other", label, faults=[full, kill])
        about = f"no room: {write} {number}, then a kill {when} {step} {n}"
        if doubts:
            return [(False, f"{about}: {'; '.join(doubts)}")]
        out = [(True, f"{about}: it counts")]
        # The same with something in the file, or with a write that had room, or with a write that never was.
        log, struck = run.watcher.log, run.coordinator.struck
        file = witness.named(witness.FILES[witness.file_of(write)[1]] + witness.TEMPORARY, number)
        # A buffered file tries once more when it is closed.
        calls = log[: struck[1]["calls"]]
        failed = [x[2] == "write" and bool(x[5]) and bool(file.fullmatch(x[3])) for x in calls]
        path = log[failed.index(True)][3]

        def with_calls(change):
            return [change(x) if f else x for x, f in zip(calls, failed)] + log[len(calls) :]

        status = {k: p.status for k, p in run.watcher.commands.items()}
        for what, changes in {
            "something in the file": {"struck": [struck[0], dict(struck[1], disk={path: [7, False]})]},
            "it had room": {"log": with_calls(lambda x: (*x[:5], 0))},
            "no write": {"log": with_calls(lambda x: (*x[:2], "read", *x[3:]))},
        }.items():
            if when == "before" and what != "it had room":
                continue  # nothing is asked of the file before
            evidence = {"faults": run.scenario["faults"], "struck": struck, "status": status, "log": log}
            found = judged(**{**evidence, "steps": run.coordinator.steps, **changes})
            out.append((bool(found), f"{about}, {what}: {'; '.join(found) or 'NOT NOTICED'}"))
        return out

    def nothing_to_remove(self):
        fault = {"at": 1, "kind": "kill", "node": "n1", "after": "remove-findings", "number": 1}
        doubts, *_ = self.run("control-one-after-the-other", "nothing-to-remove", faults=[fault])
        return not doubts, f"whole step: kill after remove-findings 1, of none: {'; '.join(doubts) or 'it counts'}"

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

    def copy(self, label, changes):
        build = self.out / label
        shutil.copytree(self.build, build)
        for file, line, other in changes:
            path = build / "source/neuralsurgeon" / file
            before, found, after = path.read_text().partition(line)
            assert found and line not in after, (file, line)
            path.write_text(before + other + after)
        return build

    def broken(self, label, changes, name, faults):
        """A copy of NeuralSurgeon that breaks n5. The same faults break nothing in the real one."""
        build = self.copy(label, changes)
        doubts, real, _ = self.run(name, f"real-{label}", faults=faults)
        more, failed, _ = self.run(name, f"broken-{label}", faults=faults, build=build)
        good = not doubts and not more and not real and failed == ["n5"]
        return good, f"altered: NeuralSurgeon, {label}: {doubts + more or ''} fails {' '.join(failed) or 'NOTHING'}"

    def deaf(self):
        """A training that goes on where its scenario ends it. No fault of the scenario tells."""
        name = "control-stopped-no-scheduler"
        doubts, *_ = self.unchanged(name)
        more, *_ = self.run(name, "broken-deaf", build=self.copy("deaf", DEAF))
        good = not doubts and any("trained on after step" in d for d in more)
        return good, f"altered: NeuralSurgeon, deaf to a stop: {'; '.join(doubts + more) or 'NOT NOTICED'}"

    def chosen(self, alter):
        name, label = "fallback-without-state", f"chosen-{alter.__name__ if alter else 'unaltered'}"
        watcher = altering(2, "list-snapshots", alter) if alter else checks.Watcher
        doubts, failed, run = self.run(name, label, watcher=watcher, faults=CHOSEN)
        good = not doubts and run.watcher.result(checks.N3) == ("fail" if alter else "pass")
        return good, f"altered: killed when it has chosen, {label}: fails {' '.join(failed + doubts) or 'NOTHING'}"

    def refused(self):
        """Ctrl-C within a call of the scheduler, where there is none."""
        scenario = json.loads((harness.HERE / "scenarios/control-stopped-no-scheduler.json").read_text())
        next(w["train"] for w in scenario["workload"] if "train" in w)["end"]["by"] = "interrupt"
        path = self.out / "impossible.json"
        path.write_text(json.dumps(scenario))
        try:
            harness.load(path)
        except SystemExit as e:
            return "there is no scheduler" in str(e), f"refused: {e}"
        return False, "refused: an interrupt without a scheduler: NOT NOTICED"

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
    # The model of the first commit has no heartbeat, so there a step of the optimizer is no more than one note.
    since = {"claim-dir": ("repaired", "settled", "kept"), "heartbeat": ("kept",)}
    since["optimizer-step"] = since["claim-dir"]
    several = [s for s in MORE_THAN_ONE_CALL if c.version in since.get(s, WRONG)]
    altered = ALTERED + ALTERED_SINCE.get(c.version, ())
    # These threads wait for the runs, of which c.pool does a.jobs at a time.
    with concurrent.futures.ThreadPoolExecutor(100) as pool:
        places = [pool.submit(c.places, n) for n in faulty]
        jobs = [pool.submit(c.wrong, *w) for w in WRONG[c.version]]
        jobs += [pool.submit(c.altered, i, *x) for i, x in enumerate(altered, 1)] + [pool.submit(c.differs)]
        jobs += [pool.submit(c.broken, *b) for b in BROKEN] if c.version == "kept" else []
        jobs += [pool.submit(c.deaf), pool.submit(c.refused)]
        jobs += [pool.submit(c.chosen, x) for x in (None, silent, newest_is_complete)]
        jobs += [pool.submit(c.whole_steps, x) for x in several] + [pool.submit(c.evidence, n) for n in faulty]
        # The first commit writes nothing more after a write of the recorded numbers that failed.
        no_room = NO_ROOM[:3] if c.version == "found" else NO_ROOM
        jobs += [pool.submit(c.no_room, *x) for x in no_room]
        jobs += [pool.submit(c.nothing_to_remove)] if c.version in ("settled", "kept") else []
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

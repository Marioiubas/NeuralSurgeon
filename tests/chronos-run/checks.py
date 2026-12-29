"""What the files say after each step, and the eight checks of Chronos's ADR-0073 on that.

Everything here is read from outside, while every process is held: the run directories, the registry, what gate.c wrote,
and what the training loop said of its own steps. The rules are those of Chronos's checker (`rust/src/neuralsurgeon/`),
written anew for real files. A result is `pass`, `fail` or `not_exercised`.
"""

import errno
import hashlib
import json
import re

import witness
from coordinator import IN_RUN, TEMPORARY, Doubt

FRESH = 15  # seconds: NeuralSurgeon takes a run as alive for so long after a heartbeat
CHECKS = (
    "n1-final-name-is-complete",
    "n2-resumed-as-uninterrupted",
    "n3-newest-complete-snapshot",
    "n4-missing-steps-are-counted",
    "n5-clean-means-all-was-seen",
    "n6-one-run-per-directory",
    "n7-registered-is-there",
    "n8-adapter-has-its-files",
)
N1, N2, N3, N4, N5, N6, N7, N8 = range(8)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "neuralsurgeon.json")


def ranges(numbers):
    out = []
    for n in sorted(numbers):
        if out and out[-1][1] + 1 == n:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def read_json(path):
    """What a JSON file says; None if it is not there or not whole."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def whole(path, kind=None):
    """Whether a reader of this kind of file can read all of it."""
    kind = kind or path.suffix
    if kind == ".json":
        return read_json(path) is not None
    if kind == ".parquet":
        import pyarrow.parquet as pq

        try:
            pq.read_table(path)
        except Exception:  # pyarrow has several errors for a damaged file
            return False
        return True
    if kind == ".pt":
        return read_pt(path) is not None
    return True


def read_pt(path):
    import torch

    try:
        return torch.load(path, weights_only=True)
    except Exception:  # torch has several errors for a damaged file
        return None


class Watcher:
    def __init__(self, scenario, version, world, adapters, reference):
        self.scenario, self.version, self.world = scenario, version, world
        self.settled, self.kept = version in ("settled", "kept"), version == "kept"
        self.scheduler = scenario["cluster"].get("scheduler", "none")
        self.adapters = adapters  # id -> (word, folder)
        self.reference = reference
        self.runs, self.registry = world / "runs", world / "home" / "registry"
        self.saw = [0] * len(CHECKS)
        self.failed = {c: [] for c in CHECKS}
        self.said = set()
        self.now = self.clock = lambda: 0  # in ticks, and as the processes see it
        self.commands = {}  # those that started
        self.wrote = {}  # inode -> the command that wrote this file last
        self.owner = {}
        self.history = {}  # command -> its lineage's steps
        self.made_by, self.start = {}, {}
        self.behind, self.untold, self.told = {}, set(), set()
        self.lost = {}  # command -> calls of the scheduler that were counted and may have changed nothing
        self.beats = {}  # run directory -> the time in its last heartbeat
        self.looked = {}  # analyses that rightly found a run without a fresh heartbeat, and which
        self.ending = set()  # commands whose writing thread is done. What they beat now is the last heartbeat
        self.last_beat = set()  # those that wrote it, or had no room for it, and came to it without a fresh one
        self.late = set()  # analyses that saved their findings after the run had ended, or saw that it had
        self.swept = set()  # who has looked for findings to remove after the run had ended
        self.excused = 0
        self.listed = {}
        self.warned = {}  # command -> what it has said while it loads
        self.seen, self.found_by = {}, {}
        self.reported = {}
        self.at_work = {}
        self.unlike = 0
        self.batches = []  # the size of each batch in bytes, of all commands
        self.log = []  # (command, thread, call, name, new name, error number)
        self.dirs = set()

    def fail(self, check, about, message):
        if (check, str(about)) not in self.said:
            self.said.add((check, str(about)))
            self.failed[CHECKS[check]].append(f"t={self.now()}: {message}")

    def result(self, check):
        if self.failed[CHECKS[check]]:
            return "fail"
        return "pass" if self.saw[check] else "not_exercised"

    # ------------------------------------------------------------ the files

    def meta(self, d):
        return read_json(self.runs / d / "meta.json")

    def findings(self, d):
        """The findings of severity warning or error; None if there is no such file or it is not whole."""
        found = read_json(self.runs / d / "findings.json")
        return None if found is None else [f for f in found if f["severity"] in ("warning", "error")]

    def rows(self, d, command):
        """The steps that a directory has both kinds of numbers for, from one command."""
        import pyarrow.parquet as pq

        def of(kind):
            out = set()
            for part in (self.runs / d / kind).glob("part-*.parquet"):
                if self.wrote.get(part.stat().st_ino) != command or not whole(part):
                    continue
                out |= set(pq.read_table(part, columns=["step"]).column("step").to_pylist())
            return out

        return of("stats") & of("scalars")

    def records(self):
        found = (read_json(p) for p in (self.registry / "adapters").glob("*.json"))
        return sorted((r for r in found if r), key=lambda r: self.word(r["id"]))

    def word(self, id):
        return self.adapters[id][0] if id in self.adapters else id

    def show(self, r):
        return f"{r['name']}@{r['version']}={self.word(r['id'])}" if r.get("name") else self.word(r["id"])

    def has_files(self, id):
        source = self.adapters[id][1]
        copy = self.registry / "adapter_files" / id
        return all((copy / f).is_file() and (copy / f).read_bytes() == (source / f).read_bytes() for f in ADAPTER_FILES)

    # ------------------------------------------------------------ what happened

    def started(self, p):
        self.commands[p.number] = p
        if p.verb == "analyze":
            self.at_work[p.number] = p.args["run"]

    def before(self, p, here):
        if here[0] == "analyze":
            d = p.dir or p.args["run"]
            self.seen[p.number] = {c: self.rows(d, c) for c in self.history}
        if here[0] == "list-snapshots" and self.scheduler != "none":
            self.listed[p.number] = self.to_choose(p)
        if here[0] == "read-findings" and self.settled:
            self.all_seen(p.args["run"], stays=False)
        # When the run last said that it goes on, and not whether that is still there: a run that takes it away before
        # it has ended is what was repaired as T17.
        if here[0] == "read-status" and self.has_ended(p.args["run"]):
            self.late.add(p.number)
        elif here == ("read-status", 1) and self.still(p.args["run"]):
            self.looked[p.number] = p.args["run"]

    def after(self, p, here, done):
        """A step is done, or was tried. Every process is held."""
        self.follow(p)
        for note in p.notes:
            self.take(p, note)
        p.notes.clear()
        if here[0] == "join":
            self.ending.add(p.number)
        if here[0] in ("make-dir", "claim-dir") and p.dir:
            self.saw[N6] += 1
            self.at_work[p.number] = p.dir
            self.dirs.add(p.dir)
            first = self.owner.setdefault(p.dir, p.number)
            if first != p.number:
                self.fail(N6, p.number, f"commands {first} and {p.number} both record in {p.dir}")
        if here[0] in ("clear-copy", "remove-files", "rename-copy", "rename-record"):
            for r in self.records():
                self.saw[N8] += 1
                if not self.has_files(r["id"]):
                    self.fail(N8, r["id"], f"{self.show(r)} is registered, and its files are not there")

    def follow(self, p):
        for tid, call, name, to, error in p.log_lines():
            self.log.append((p.number, tid, call, name, to, error))
            self.heartbeats(p, call, name, to, error)
            # A second training of the same name finds the directory there, and at the first pin goes on in it.
            joined = call == "mkdir" and error == errno.EEXIST and self.version == "found"
            of = IN_RUN.match(name)
            if call == "unlink" and of and of[2] == "findings.json" and self.has_ended(of[1]):
                self.swept.add(p.number)
            if error and not joined:
                continue
            path = self.world / name
            if call == "mkdir" and p.dir is None and (m := re.match(r"runs/([^/]+)(/stats)?$", name)):
                p.dir = m[1]
            if call == "write" and path.exists():
                self.wrote[path.stat().st_ino] = p.number
            if call == "rename":
                self.renamed(p, to)

    def still(self, d):
        """Whether this run has not said for longer than an analysis waits that it goes on."""
        return self.clock() - self.beats.get(d, 0) > FRESH

    def has_ended(self, d):
        return (self.meta(d) or {"status": "running"})["status"] != "running"

    def heartbeats(self, p, call, name, to, error):
        m = IN_RUN.match(TEMPORARY.sub("", name))
        if not m or m[2] != "control/live.json" or not (call == "rename" or (call == "write" and error)):
            return
        d = m[1]
        # A run that had a heartbeat shortly before its last one was only busy when it was found still. FORMAT.md does
        # not name that, nor one that came to its last one in time and stood still only then. One that leaves it out is
        # excused nothing.
        if p.number in self.ending:
            self.ending.discard(p.number)
            if self.still(d):
                self.last_beat.add(p.number)
            else:
                self.looked = {n: of for n, of in self.looked.items() if of != d}
        if not error:
            # The time in it, as NeuralSurgeon reads it: it may have been old when the file got its name.
            self.beats[d] = (read_json(self.world / to) or {}).get("time", 0)

    def renamed(self, p, to):
        path = self.world / to
        if path.parent == self.registry / "adapter_files":
            self.saw[N1] += 1
            if not self.has_files(path.name):
                self.fail(N1, to, f"{to} has not all of its files")
            return
        if not path.exists():
            return
        # The scenarios do not know every file. A damaged one is a fault all the same; a whole one counts for nothing.
        kinds = [pattern for name, pattern in witness.FILES.items() if name != "tensors"]
        self.saw[N1] += any(witness.named(pattern).fullmatch(to) for pattern in kinds)
        if not whole(path):
            self.fail(N1, to, f"{to} is not complete")
        elif path.parent == self.registry / "adapters":
            self.saw[N7] += 1
            new = read_json(path)
            for r in self.records():
                same = (r["name"], r["version"]) == (new["name"], new["version"])
                if r["id"] != new["id"] and new["version"] is not None and same:
                    self.fail(N7, self.show(new), f"{self.show(new)} and {self.show(r)} have the same name and version")
            self.still_there()
        elif path.name == "findings.json":
            self.found_by[path.parent.name] = p.number
            (self.late.add if self.has_ended(path.parent.name) else self.late.discard)(p.number)

    def still_there(self):
        there = [(r["id"], r["name"], r["version"]) for r in self.records()]
        for command, r in self.reported.items():
            if (r["id"], r["name"], r["version"]) not in there:
                self.fail(N7, command, f"command {command} reported {self.show(r)}, and the registry does not have it")

    def take(self, p, note):
        if "trained" in note:
            self.stepped(p, note)
        elif "warning" in note:
            self.warned.setdefault(p.number, []).append(note["warning"])
        elif "warnings" in note:
            self.chosen(p, note["warnings"])
        elif "loaded" in note:
            self.loaded(p, note)
        elif "batch" in note:
            self.batches.append(note["batch"])
        elif "registered" in note:
            p.registered = note["registered"]
        elif "judged" in note:
            p.verdict = note["judged"]
        elif "status" in note:
            p.own_status = note["status"]

    # ------------------------------------------------------------ n2 and n3

    def to_choose(self, p):
        """The newest snapshot that may be used, and the newest that is complete."""
        folder = self.runs / p.args["from"] / "snapshots"
        steps = sorted(int(f.stem[5:]) for f in folder.glob("step-*.pt"))
        may = [s for s in steps if s <= p.args.get("step", s)] or steps[:1]
        if not may:
            return None
        complete = [s for s in may if whole_state(folder / f"state-{s:07d}.pt")]
        return may[-1], complete[-1] if complete else may[-1]

    def used(self, p):
        """The snapshot that was opened."""
        names = [name for c, _, call, name, *_ in self.log if c == p.number and call == "read"]
        found = [re.match(r"runs/[^/]+/snapshots/step-(\d+)\.pt$", n) for n in names]
        return next((int(m[1]) for m in found if m), None)

    def chosen(self, p, warnings):
        early = [w for w in warnings if "the run ended early, it seems" in w]
        if early:
            self.told.add(p.number)
            p.unknown = "nothing tells whether your loop" in early[0]
        self.choice(p, self.used(p), warnings)

    def choice(self, p, used, warnings):
        if not (choice := self.listed.pop(p.number, None)):
            return
        newest, right = choice
        said = any("has no saved scheduler/scaler state" in w for w in warnings)
        wrong = used != right or said != (right != newest)
        if wrong or right != newest:
            self.saw[N3] += 1
        if wrong:
            how = "said so" if said else "said nothing"
            message = (
                f"used snapshot {used} of {p.args['from']} and {how}; the newest is {newest}, the newest complete one"
            )
            self.fail(N3, p.number, f"command {p.number} {message} {right}")

    def cut_short(self, p):
        """A resume that ended while it was loading. It has chosen a snapshot when it asks for the file, and has said by
        then if that is an older one."""
        if p.number in self.start:
            return
        used, here = self.used(p), p.main.at or (None, 0)
        asked = here[1] if used is None and here[0] == "load-snapshot" else used
        if asked is not None:
            self.choice(p, asked, self.warned.get(p.number, []))
        if used is not None and whole(self.runs / p.args["from"] / "snapshots" / f"step-{used:07d}.pt"):
            self.loaded(p, {"loaded": used, "weights": None})

    def right(self, step):
        return self.reference["steps"][step]

    def alike(self, note, step, behind, lost=()):
        """Whether a step had what the uninterrupted training's had. Its rate may be behind by so many calls of the
        scheduler, and those in `lost` may have changed nothing."""
        late = range(min(behind, step) + 1)
        rates = [self.right(step - c)["rate"] for c in late]
        if len(lost) > 1:
            raise Doubt("two calls of the scheduler were interrupted, and this harness knows the rates for one")
        rates += [self.reference["lost"][n][step - c] for n in lost for c in late]
        return note["random"] == self.right(step)["random"] and note["rate"] in rates

    def loaded(self, p, note):
        step = note["loaded"]
        d = p.args["from"]
        by = self.wrote.get((self.runs / d / "snapshots" / f"step-{step:07d}.pt").stat().st_ino)
        maker = self.commands[by]
        self.start[p.number], self.made_by[p.number] = step, by
        lineage = {k: n for k, n in self.history[by].items() if k <= step}
        self.history[p.number] = dict(lineage)
        before = self.behind.get(by, 0)
        end = maker.args.get("end") or {}
        few = len(maker.trained) <= 2
        left = self.settled and end.get("by") == "break" and end["after"] == step and few
        self.behind[p.number] = self.behind.get(p.number, 0) + before + int(left)
        state = read_pt(self.runs / d / "snapshots" / f"state-{step:07d}.pt")
        if state and state.get("unfinished"):
            self.untold.add(p.number)
        lost = self.lost.get(by, set())
        self.lost[p.number] = set(lost)
        if self.kept and state and end.get("by") == "interrupt" and end["after"] == step:
            self.lost[p.number].add(state["state"]["scheduler"]["last_epoch"])
        self.saw[N2] += 1
        good = sorted(lineage) == list(range(step + 1)) and all(
            self.alike(n, k, before, lost) for k, n in lineage.items()
        )
        exact = good and all(self.alike(n, k, 0) for k, n in lineage.items())
        if exact and note["weights"]:
            next_one = self.reference["steps"].get(step + 1)
            good = note["weights"] == (next_one["weights"] if next_one else self.reference["ended"])
        if not good:
            message = (
                f"command {p.number} loads snapshot {step} of {d}, which is not what an uninterrupted training gives"
            )
            self.fail(N2, p.number, message)
        if p.number in self.told and getattr(p, "unknown", False):
            self.behind[p.number] += 1
            untold = ("break", "late-error") if self.kept else ("break",)
            if end.get("by") not in untold and len(maker.trained) > 2:
                message = "is told that nothing tells whether a scheduler step is missing, after"
                self.fail(N2, p.number, f"command {p.number} {message} {len(maker.trained)} steps")

    def stepped(self, p, note):
        step = note["trained"]
        mine = self.history.setdefault(p.number, {})
        last = max(mine, default=None)
        mine[step] = note
        if p.number not in self.start:
            if not self.alike(note, step, 0) or note["weights"] != self.right(step)["weights"]:
                self.differs = f"step {step} of command {p.number}, never interrupted, is not that of the reference"
            return
        skipped = last is not None and last + 1 != step
        self.unlike += skipped or not self.alike(note, step, 0)
        self.saw[N2] += 1
        if p.number in self.untold and p.number not in self.told:
            self.fail(N2, p.number, f"command {p.number} goes on from a loop that was cut short, and is not told")
        self.untold.discard(p.number)
        wrong = skipped or not self.alike(note, step, self.behind[p.number], self.lost[p.number])
        # A step is noted before it changes the weights, so its own rate has no part in them.
        if not wrong and all(self.alike(n, k, 0) for k, n in mine.items() if k != step):
            wrong = note["weights"] != self.right(step)["weights"]
        if wrong:
            has, right = (f"rate {float.fromhex(n['rate']):.6g}" for n in (note, self.right(step)))
            rest = [k for k in ("random", "weights") if note[k] != self.right(step)[k]]
            message = f"goes on from snapshot {self.start[p.number]} and does step {step} with {has}; an uninterrupted"
            more = f"; other {' and '.join(rest)}" if rest else ""
            self.fail(N2, p.number, f"command {p.number} {message} training has {right}{more}")

    differs = None

    # ------------------------------------------------------------ n4, n5 and n7

    def ended(self, p):
        self.after(p, (None, 0), True)
        if p.verb == "resume":
            self.cut_short(p)
        self.at_work.pop(p.number, None)
        if p.trained and p.dir:
            self.counted(p)
        d = p.args["run"] if p.verb == "analyze" else p.dir
        if d and not (self.settled and d in self.at_work.values()):
            self.all_seen(d)
        if p.status == 0 and getattr(p, "registered", None):
            self.saw[N7] += 1
            self.reported[p.number] = p.registered
            self.still_there()

    def counted(self, p):
        meta = self.meta(p.dir)
        if not meta or meta["chronos_command"] != p.number or meta["status"] == "running":
            return
        self.saw[N4] += 1
        missing = set(p.trained) - self.rows(p.dir, p.number)
        counted = dropped_steps(meta)
        if len(missing) > counted:
            message = f"the numbers of {len(missing)} steps ({ranges(missing)}) are missing from {p.dir}"
            self.fail(N4, p.dir, f"{message}, and its meta.json counts {counted}")

    def excuses(self, analysis, run, stays):
        """Whether this analysis may have saved findings about a part of the run of this command (FORMAT.md, since
        `afa2700`): it found the run without a heartbeat for longer than one lasts, and the run came to its last one
        like that. They may only stay if the one who had to remove them was killed before that: the run what was saved
        before its end, the analysis what it saved later or left there when it saw the end."""
        removes = analysis if analysis in self.late else run
        cut = self.commands[removes].status == -9 and removes not in self.swept
        return self.kept and analysis in self.looked and run in self.last_beat and (cut or not stays)

    def all_seen(self, d, stays=True):
        meta, findings = self.meta(d), self.findings(d)
        if meta is None or findings is None:
            return
        asked = meta["status"] != "running" if self.settled else meta["status"] == "ok" and not findings
        if not asked or d not in self.found_by:
            return
        self.saw[N5] += 1
        by = meta["chronos_command"]
        done = set(self.commands[by].trained)
        unseen = done - self.seen.get(self.found_by[d], {}).get(by, set())
        if any(f["detector"] == "lost_records" for f in findings):
            unseen &= self.rows(d, by)
        if unseen and self.excuses(self.found_by[d], by, stays):
            self.excused += 1
        elif unseen:
            has = "has findings" if findings else "has no findings"
            message = f"{d} is {meta['status']} and {has}, and its detectors never saw {len(unseen)} steps"
            self.fail(N5, d, f"{message} ({ranges(unseen)})")

    # ------------------------------------------------------------ at the end

    def outcome(self, commands):
        """How each command ended, what each run directory says of itself, and what is registered."""
        out = []
        for i in range(1, commands + 1):
            p = self.commands.get(i)
            if p is None:
                end = "-"
            elif p.status is None:
                end = "running"
            elif p.status < 0:
                end = "killed"
            else:
                end = getattr(p, "verdict", None) or str(p.status)
            out.append(f"{i}:{end}")
        for d in sorted(self.dirs):
            status = rows = lost = "-"
            if meta := self.meta(d):
                status = meta["status"]
                rows = ranges(self.rows(d, meta["chronos_command"])) or "-"
                lost = f"lost-{dropped_steps(meta)}"
            out.append(f"{d}:{status}/{rows}/{lost}/{self.found(d)}")
        return " ".join(out + [self.show(r) for r in self.records()])

    def found(self, d):
        findings = self.findings(d)
        if findings is None:
            return "-"
        words = {"lost_records": "lost-records"}
        said = [f"bad-step-{f['step']}" for f in findings if f["detector"] == "nonfinite"]
        said += [words.get(f["detector"], f["detector"]) for f in findings if f["detector"] != "nonfinite"]
        return "+".join(said) or "none"

    def measurements(self, faults_not_struck):
        records = self.records()
        return {
            "commands_started": len(self.commands),
            "processes_killed": sum(p.status is not None and p.status < 0 for p in self.commands.values()),
            "run_directories": len(self.dirs),
            "steps_trained": sum(len(p.trained) for p in self.commands.values()),
            "resumed_steps_unlike": self.unlike,
            "adapters_registered": len(records),
            "adapters_without_files_at_the_end": sum(not self.has_files(r["id"]) for r in records),
            "faults_not_struck": faults_not_struck,
            **({"partial_findings_excused": self.excused} if self.kept else {}),
        }

    def struck(self, p, thread, strike):
        """Called right before a fault, while every process is held: what there is to see of the place."""
        self.follow(p)
        return witness.look(self.world, p, thread, strike, self.log)


def dropped_steps(meta):
    return (meta.get("dropped_records") or {}).get("steps", 0)


def whole_state(path):
    return path.exists() and read_pt(path) is not None


def adapter_id(folder, base):
    h = hashlib.sha256(f"base:{base}\n".encode())
    for name in ADAPTER_FILES[:2]:
        h.update(name.encode() + b"\0" + hashlib.sha256((folder / name).read_bytes()).hexdigest().encode() + b"\n")
    return "ad_" + h.hexdigest()[:16]

"""Lets the processes of a scenario go on one step at a time, and places its faults.

Every thread stops before each of its steps and asks (gate.c, worker.py). One tick is one step of each thread. Steps
that are due at the same tick are done in the order in which they were scheduled. So exactly one thread runs at any
moment, and the order is one that the operating system could have chosen. This is the clock of the model in Chronos, and
nothing else is taken from it: what a step does is up to NeuralSurgeon.
"""

import contextlib
import heapq
import json
import mmap
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

PATIENCE = 120  # seconds that a step may take before the run is given up
EPOCH = 1_800_000_000  # what the processes' wall clock shows at tick 0, in seconds


class Doubt(Exception):
    """The run did not happen as the scenario says, or this harness cannot tell."""


TEMPORARY = re.compile(r"(\.\d+-[0-9a-f]{8})?\.tmp$")
IN_RUN = re.compile(r"runs/([^/]+)/(.+)$")
COPY = re.compile(r"home/registry/adapter_files/(ad_[0-9a-f]+)(\.tmp)?(/.*)?$")
RECORD = re.compile(r"home/registry/adapters/(ad_[0-9a-f]+)\.json$")
CACHE = "home/cache/filehash.json"


class Thread:
    def __init__(self, process, connection, tid):
        self.process, self.connection, self.tid = process, connection, tid
        self.at = None  # the step it is held at
        self.last = None  # the step it did last
        self.asks = self.asked = None  # the words with which it asked for these two
        self.idle = False  # it waits for a batch
        self.over = False

    @property
    def name(self):
        return "writer" if self is self.process.writer else "main"

    def receive(self):
        try:
            data = self.connection.recv(1 << 20)
        except TimeoutError:
            raise Doubt(f"command {self.process.number} did not come to its next step within {PATIENCE} s") from None
        except ConnectionResetError:
            data = b""
        if not data:
            raise Doubt(f"command {self.process.number} ended on its own, after {self.last}")
        return data.decode().split("\t")

    def answer(self, error=0):
        with contextlib.suppress(BrokenPipeError):
            self.connection.send(struct.pack("i", error))


class Process:
    """The process of one command."""

    def __init__(self, number, node, verb, args, popen, log, output):
        self.number, self.node, self.verb, self.args = number, node, verb, args
        self.popen, self.log, self.output = popen, log, output
        self.main = self.writer = None
        self.waiting = {}  # connections that nobody has asked for yet
        self.puts = self.gets = 0
        self.closing = False
        self.ending = False  # it is closing, and has written tensors.json
        self.dir = None  # the run directory it records in
        self.first = 0  # the step its loop starts with
        self.trained = {}
        self.notes = []
        self.reads = None  # how often the digests were read since the look at the weights began
        self.removed = None
        self.copying = False
        self.analyses = 0
        self.findings_removed = 0
        self.status = None  # its exit status, or -9
        self.log_seen = 0

    @property
    def next_step(self):
        return max(self.trained) + 1 if self.trained else self.first

    def log_lines(self):
        """What gate.c wrote since the last look: (thread, call, name, new name, error number)."""
        with open(self.log) as f:
            f.seek(self.log_seen)
            text = f.read()
            self.log_seen = f.tell()
        lines = [line.split("\t") for line in text.splitlines()]
        return [(int(t), call, name, to, int(error)) for t, call, name, to, error in lines]


class Coordinator:
    def __init__(self, scenario, version, world, folder, start, watcher, tick):
        self.scenario, self.version, self.world, self.folder = scenario, version, world, folder
        self.settled = version in ("settled", "kept")
        self.tick = tick  # how many seconds the processes' wall clock shows for a tick
        self.start_process, self.watcher = start, watcher
        self.heap, self.sequence, self.now = [], 0, 0
        self.queues = {}  # node -> commands that wait
        self.busy = {}  # node -> its process
        self.strikes = [dict(f, number_of=i) for i, f in enumerate(scenario["faults"], 1)]
        self.rooms = []
        self.steps = []  # (tick, node, thread, command, step, number)
        self.struck = []
        self.page = open(folder / "shared", "w+b")  # noqa: SIM115 (closed in close())
        self.page.truncate(4096)
        self.shared = mmap.mmap(self.page.fileno(), 4096)
        self.show_time()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        # Not in the run's folder: the name of a socket may have 107 characters at most.
        self.socket = Path(tempfile.mkdtemp(prefix="chronos-run-")) / "socket"
        self.listener.bind(str(self.socket))
        self.listener.listen(64)
        self.listener.settimeout(1)
        self.processes = []

    def close(self):
        for p in self.processes:
            if p.popen.poll() is None:
                p.popen.kill()
            p.popen.wait()
            for t in (p.main, p.writer):
                if t:
                    t.connection.close()
        self.listener.close()
        self.shared.close()
        self.page.close()
        shutil.rmtree(self.socket.parent)

    # ------------------------------------------------------------ time and room

    def show_time(self):
        struct.pack_into("q", self.shared, 0, EPOCH * 10**9 + int(self.now * self.tick * 10**9))

    def set_full(self, full):
        struct.pack_into("i", self.shared, 8, int(full))

    def push(self, due, what):
        self.sequence += 1
        heapq.heappush(self.heap, (due, self.sequence, what))

    # ------------------------------------------------------------ connections

    def thread(self, process, tid):
        """The connection of a thread of this process: its main thread, or with None the one that is not."""
        until = time.monotonic() + PATIENCE
        while True:
            for t in process.waiting:
                if t == tid or (tid is None and t != process.popen.pid):
                    return Thread(process, process.waiting.pop(t), t)
            try:
                connection, _ = self.listener.accept()
            except TimeoutError:
                if process.popen.poll() is not None:
                    raise Doubt(f"command {process.number} ended before its first step") from None
                if time.monotonic() > until:
                    raise Doubt(f"command {process.number} did not start within {PATIENCE} s") from None
                continue
            connection.settimeout(PATIENCE)
            hello, pid, t = connection.recv(100).decode().split("\t")
            owner = next((p for p in self.processes if p.popen.pid == int(pid)), None)
            if hello != "hello" or owner is None:
                raise Doubt("an unknown process asked")
            owner.waiting[int(t)] = connection

    # ------------------------------------------------------------ what a call means

    def meaning(self, p, words):
        """The step that a call on a file belongs to, or None if the scenario knows none."""
        call, name, to = words
        temporary = bool(TEMPORARY.search(name))
        final = TEMPORARY.sub("", name)
        if (m := COPY.match(name)) and p.verb == "register":
            _, copy, within = m.groups()
            if not copy:
                return ("remove-files", 1)
            if call == "mkdir" and not within:
                p.copying = True
                return ("make-copy", 1)
            if call == "rename":
                return ("rename-copy", 1)
            return ("fill-copy", 1) if p.copying else ("clear-copy", 1)
        if call == "read":
            return self.reading(p, name)
        if final == CACHE or RECORD.match(final):
            return (f"{call}-{'cache' if final == CACHE else 'record'}", 1) if call != "unlink" and temporary else None
        if not (m := IN_RUN.match(final)):
            return None
        directory, inside = m.groups()
        if call == "mkdir":
            return ("make-dir", 1) if self.version == "found" and p.dir is None else None
        if call == "unlink":
            return None if temporary else self.removing(p, inside)
        if not temporary:
            return None  # events.jsonl: the step is where the event is added
        if inside == "meta.json":
            return (f"{call}-{'final-meta' if p.closing else 'meta'}", self.meta_number(p))
        if inside == "tensors.json":
            p.ending = p.closing and call == "rename"
            return (f"{call}-tensors", 1) if p.closing and self.settled else None
        if inside == "findings.json":
            return (f"{call}-findings", p.analyses)
        if inside == "control/live.json" and self.version == "kept":
            # Only the last one is a step of its own. The others come within a step of the training.
            return ("heartbeat", 1) if p.ending else None
        if m := re.match(r"(stats|scalars)/part-(\d+)\.parquet$", inside):
            return (f"{call}-{m[1]}", int(m[2]))
        if m := re.match(r"snapshots/(step|state)-(\d+)\.pt$", inside):
            return (f"{call}-{'snapshot' if m[1] == 'step' else 'state'}", int(m[2]))
        return None

    def meta_number(self, p):
        if p.closing or not p.trained:
            return p.next_step
        return p.next_step - 1  # it is written within the step, before the count goes up

    def reading(self, p, name):
        if name == CACHE:
            if p.reads is None:
                return None  # the digest of the small file beside the weights
            p.reads += 1
            return ("read-cache", p.reads)
        if p.verb == "resume" and (m := re.match(r"runs/[^/]+/snapshots/(step|state)-(\d+)\.pt$", name)):
            return ("load-snapshot" if m[1] == "step" else "load-state", int(m[2]))
        return None

    def removing(self, p, inside):
        if m := re.match(r"snapshots/step-(\d+)\.pt$", inside):
            p.removed = int(m[1])
            return ("remove-snapshot", p.removed)
        if (m := re.match(r"snapshots/state-(\d+)\.pt$", inside)) and p.removed == int(m[1]):
            # Without a scheduler there is never such a file, and the attempt is no step.
            return ("remove-state", p.removed) if self.scenario["cluster"]["scheduler"] != "none" else None
        if self.settled:
            if inside == "findings.json":
                p.findings_removed += 1
                return ("remove-findings", 3 if p.verb == "analyze" else p.findings_removed)
            if inside == "control/live.json" and p.closing:
                return ("remove-heartbeat", 1)
        return None

    # ------------------------------------------------------------ going on

    def go_on(self, thread, kill_after=False):
        """Lets a thread go on until its next step, its end or an empty queue. With `kill_after`, only until its step is
        over. Returns whether it is."""
        p = thread.process
        step, thread.at = thread.at, None
        if step:
            thread.last, thread.asked = step, thread.asks
            thread.answer()
        while True:
            words = thread.asks = thread.receive()
            kind = words[0]
            if kind == "note":
                self.take_note(p, json.loads(words[1]))
            elif kind == "step":
                here = (words[1], int(words[2]))
                if here == step and here[0] != "lock":
                    pass  # it is held at its first call already
                else:
                    if here == ("read-cache", 1):
                        p.reads = 0
                    if here[0] == "analyze":
                        p.analyses = here[1]
                    thread.at = here
                    return here != step
            elif kind == "queue" and words[1] == "put":
                p.puts += 1
            elif kind == "queue":
                if p.puts == p.gets:
                    thread.idle = True
                    return True
                p.gets += 1
            elif kind == "writer" and words[1] == "end":
                thread.answer()
                thread.over = True
                return True
            elif kind == "closing":
                p.closing = True
            elif kind == "ready":
                return True  # it is answered when its command starts
            elif kind == "writer":
                pass
            else:
                here = self.meaning(p, words)
                known = here is not None and here != step and here != ("read-cache", 1)
                if known:
                    thread.at = here
                    return True
                if kill_after and here != step and self.is_over(thread):
                    return True
            thread.answer()

    def is_over(self, thread):
        """Whether the step is over when the thread asks for a file of no step. One call on a file is over then. A step
        that worker.py announces may use such files itself, and is over when the next step comes."""
        return thread.asked[0] != "step"

    def take_note(self, p, note):
        p.notes.append(dict(note, tick=self.now))
        if "trained" in note:
            p.trained[note["trained"]] = note
        if "loaded" in note:
            p.first = note["loaded"] + 1

    def wake_writer(self, p):
        """The writing thread takes what is in the queue. Returns whether it has a step to do now that it had not."""
        if p.puts == p.gets or (p.writer and not p.writer.idle):
            return False
        if p.writer is None:
            p.writer = self.thread(p, None)
            self.go_on(p.writer)
            return p.writer.at is not None
        p.gets += 1
        p.writer.idle = False
        p.writer.answer()
        self.go_on(p.writer)
        return p.writer.at is not None

    # ------------------------------------------------------------ faults

    def take(self, strikes, wanted):
        for i, s in enumerate(strikes):
            if wanted(s):
                return strikes.pop(i)
        return None

    def names(self, s, when, here):
        """Whether a fault, or the end of a full disk, names this step."""
        return s.get(when) == here[0] and s.get("number") in (None, here[1])

    def strike(self, s, thread, when, here):
        p, number = thread.process, s.get("number")
        self.struck.append(
            {
                "fault": s["number_of"],
                "kind": s["kind"],
                "tick": self.now,
                "node": p.node,
                "command": p.number,
                "when": when,
                "step": s.get(when, here[0]),  # what the scenario says, and not what the coordinator saw
                "number": here[1] if number is None else number,
                "ticks": s.get("ticks"),
                "thread": thread.name,
                "done": len(self.steps),
            }
        )
        self.struck[-1] = self.watcher.struck(p, thread, self.struck[-1])

    def turn(self, thread):
        p = thread.process
        if self.busy.get(p.node) is not p or thread.at is None:
            return
        here = thread.at
        due = lambda s: s["node"] == p.node and s["at"] <= self.now  # noqa: E731
        s = self.take(self.strikes, lambda s: s["kind"] == "pause" and due(s) and self.names(s, "before", here))
        if s:
            self.strike(s, thread, "before", here)
            self.push(self.now + s["ticks"], thread)
            return
        room = self.take(self.rooms, lambda r: r["node"] == p.node and self.names(r, "before", here))
        s = self.take(self.strikes, lambda s: s["kind"] == "full" and due(s) and self.names(s, "before", here))
        if room:
            self.set_full(False)
            self.strike(room, thread, "before", here)
        if s:
            self.set_full(True)
            if "until" in s:
                until = {"before": s["until"], "number": s.get("until_number"), "number_of": s["number_of"]}
                self.rooms.append(dict(until, kind="room", node=p.node))
            self.strike(s, thread, "before", here)
        kill = lambda when: lambda s: s["kind"] == "kill" and due(s) and self.names(s, when, here)  # noqa: E731
        if s := self.take(self.strikes, kill("before")):
            self.strike(s, thread, "before", here)
            self.kill(p)
            return
        if here[0] == "join" and not p.writer.over:
            self.push(self.now + 1, thread)
            return
        self.steps.append((self.now, p.node, thread.name, p.number, *here))
        self.watcher.before(p, here)
        if here[0] == "exit":
            thread.answer()
            try:
                p.status = p.popen.wait(PATIENCE)
            except subprocess.TimeoutExpired:
                raise Doubt(f"command {p.number} did not end") from None
            self.ended(p)
            return
        after = next((s for s in self.strikes if kill("after")(s)), None)
        done = self.go_on(thread, kill_after=after is not None)
        self.watcher.after(p, here, done)
        if after and done:
            self.strikes.remove(after)
            self.strike(after, thread, "after", here)
            self.kill(p)
            return
        if thread is p.main and self.wake_writer(p):
            self.push(self.now + 1, p.writer)
        if thread.at:
            self.push(self.now + 1, thread)

    def kill(self, p):
        p.popen.send_signal(signal.SIGKILL)
        p.status = p.popen.wait(PATIENCE)
        self.ended(p)

    # ------------------------------------------------------------ commands

    def ended(self, p):
        self.busy[p.node] = None
        self.watcher.ended(p)
        self.start_next(p.node)

    def start_next(self, node):
        if self.busy.get(node) or not self.queues.get(node):
            return
        p = self.queues[node].pop(0)
        self.busy[node] = p
        self.watcher.started(p)
        p.main.answer()
        self.go_on(p.main)
        self.push(self.now + 1, p.main)

    def arrive(self, p):
        self.queues.setdefault(p.node, []).append(p)
        self.start_next(p.node)

    def run(self):
        for number, w in enumerate(self.scenario["workload"], 1):
            verb = next(k for k in w if k not in ("at", "node"))
            self.processes.append(self.start_process(number, w["node"], verb, w[verb]))
        for p in self.processes:
            p.main = self.thread(p, p.popen.pid)
            self.go_on(p.main)
        for p, w in zip(self.processes, self.scenario["workload"]):
            self.push(w["at"], p)
        horizon = self.scenario.get("horizon", 2000)
        while self.heap and self.heap[0][0] <= horizon:
            self.now, _, what = heapq.heappop(self.heap)
            self.show_time()
            if isinstance(what, Process):
                self.arrive(what)
            else:
                self.turn(what)
        if self.heap:
            raise Doubt(f"the scenario was not over at tick {horizon}")

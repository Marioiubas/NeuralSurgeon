#!/usr/bin/env python3
"""Runs scenarios of Chronos with real training processes and writes down what happened (see README.md).

    harness.py BUILD OUT [--scenarios DIR] [--runs N] [--jobs N] [--known] [NAME ...]

BUILD is what build.sh made. Each run gets a folder in OUT with an observation (`chronos-observation/1`), a record of
its steps, and everything the processes left. The exit status is 1 if a run did not happen as its scenario says, or
with --known if it had another result than is known.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402
import witness  # noqa: E402
from coordinator import EPOCH, Coordinator, Doubt, Process  # noqa: E402

# Pins for research only. They accept nothing. The word says which steps the source has.
PINS = {
    "6f4e202382d7b98fb6249fb90953b52b5bff42d5471436ad369a3bf9d4aab941": "found",
    "de4f3687d6dcc5035ac9fdf4fbbe1f4e749a066bc4fac85b3dbc1972eff77eb4": "repaired",
    "1c74c4f7d6024c1297a49c81cb1db77612b20c1a022ec23918d7931c6322f0af": "settled",
    "afa2700607fc973e22392ae176049125bf2dc26c5e097710320e804e12c0b590": "kept",
}
MODEL = "neuralsurgeon-run-"
BASE = "bm_0000000000000000"
DEFAULTS = {
    "nodes": 1,
    "steps": 20,
    "snapshot_every": 5,
    "keep_snapshots": 3,
    "flush_every": 5,
    "queue": 100,
    "scheduler": "none",
}
TIME = "1 tick = one step of each thread, {} s on the processes' clock; the coordinator lets one thread at a time go on"


BYTES_PER_STEP = 816  # about what a step of this training puts in the writer's queue, but for the first batch


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", HERE, *args], capture_output=True, text=True, check=True).stdout.strip()


def digests(build):
    """Of what build.sh made: the source of NeuralSurgeon, the archive that it came in, and gate.so. The first is that
    of a list with a line for each file: its name, a zero byte and its SHA-256."""
    source, h = build / "source", hashlib.sha256()
    for f in sorted(source.rglob("*")):
        if "__pycache__" in f.parts:
            raise SystemExit(f"{f} is not from the commit, and Python would use it")
        if f.is_file():
            h.update(f"{f.relative_to(source)}\0{sha256(f)}\n".encode())
    archive, gate = sha256(build / "source.tar"), sha256(build / "gate.so")
    return {"source_sha256": h.hexdigest(), "archive_sha256": archive, "gate_sha256": gate}


def revision_of(build):
    """The commit in this folder, if it is still what build.sh made of it."""
    info = json.loads((build / "build.json").read_text())
    if any(info.get(k) != v for k, v in digests(build).items()):
        raise SystemExit(f"{build} is not what build.sh made")
    return info["revision"]


def load(path):
    """A scenario, with its defaults. One that this harness cannot do is refused."""
    s = json.loads(path.read_text())
    if s["schema"] != "chronos-scenario/1" or not s["model"].startswith(MODEL):
        raise SystemExit(f"{path.name}: not a scenario for NeuralSurgeon's runs")
    if any(s.get("conditions", {}).values()):
        raise SystemExit(f"{path.name}: steps of different lengths and lost messages are not for this harness")
    s["cluster"] = {**DEFAULTS, **s.get("cluster", {})}
    s.setdefault("faults", [])
    ends = [e["by"] for w in s["workload"] for v in ("train", "resume") if (e := w.get(v, {}).get("end"))]
    if "interrupt" in ends and s["cluster"]["scheduler"] == "none":
        raise SystemExit(f"{path.name}: Ctrl-C comes within a call of the scheduler here, and there is no scheduler")
    s["file"], s["sha256"], s["pin"] = path.name, sha256(path), s["model"].removeprefix(MODEL)
    return s


class Run:
    """One run of one scenario at one commit."""

    def __init__(self, build, scenario, number, folder, tick=None, parts=(Coordinator, checks.Watcher)):
        self.build, self.scenario, self.number, self.folder = build, scenario, number, folder
        self.info = json.loads((build / "build.json").read_text())
        self.version = PINS[self.info["revision"]]
        self.parts = parts  # check_harness.py has its own
        # NeuralSurgeon writes its heartbeat once a second and takes a run as alive for 15 s. The models of the later
        # commits say that these are 15 ticks. At the found commit a heartbeat on a full disk ends the training, and its
        # model has no heartbeat; so there a tick is as short as a training step, and only the first is due (README.md).
        full = any(f["kind"] == "full" for f in scenario["faults"])
        self.tick = tick or (0.001 if self.version == "found" and full else 1)
        self.world = folder / "world"
        for d in (self.world / "runs", self.world / "home", folder / "adapters", folder / "logs"):
            d.mkdir(parents=True)

    # ------------------------------------------------------------ processes

    def order(self, number, verb, args, gated=True):
        order = {
            "command": number,
            "verb": verb,
            "args": args,
            "settings": self.scenario["cluster"],
            "version": self.version,
            "source": str(self.build / "source"),
            "world": str(self.world),
            "adapters": str(self.folder / "adapters"),
            "gated": gated,
            "queue_bytes": self.queue_bytes(),
            "notes": str(self.folder / "logs" / f"{verb}.jsonl"),
        }
        path = self.folder / "logs" / f"{number}-{verb}.json"
        path.write_text(json.dumps(order, indent=1))
        return path

    def queue_bytes(self):
        """`max_pending_bytes` for a queue of so many batches. The scenario counts batches, and RunWriter bytes."""
        c = self.scenario["cluster"]
        if c["queue"] >= DEFAULTS["queue"]:
            return None
        return int((c["queue"] + 0.5) * BYTES_PER_STEP * c["flush_every"])

    def spawn(self, order, output, gate_log=None):
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR")}
        env.update(
            PYTHONPATH=str(self.build / "source"),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONHASHSEED="0",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NO_COLOR="1",
        )
        if gate_log:
            env.update(
                LD_PRELOAD=str(self.build / "gate.so"),
                GATE_ROOT=str(self.world),
                GATE_SOCKET=str(self.coordinator.socket),
                GATE_SHARED=str(self.folder / "shared"),
                GATE_LOG=str(gate_log),
            )
        with open(output, "wb") as out:
            command = [sys.executable, "-P", str(HERE / "worker.py"), str(order)]
            return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=env, cwd=self.folder)

    def start(self, number, node, verb, args):
        output, log = (self.folder / "logs" / f"{number}-{verb}.{end}" for end in ("txt", "calls"))
        log.touch()
        popen = self.spawn(self.order(number, verb, args), output, log)
        return Process(number, node, verb, args, popen, log, output)

    # ------------------------------------------------------------ what is there before

    def make_adapters(self):
        """The adapters that the scenario names, and the digests that are known from the start: those of the small file
        that NeuralSurgeon hashes beside the weights. The scenario speaks of the weights alone."""
        words = {w[v]["adapter"] for w in self.scenario["workload"] for v in ("hash", "register") if v in w}
        known, adapters = {}, {}
        for word in sorted(words):
            d = self.folder / "adapters" / word
            d.mkdir()
            (d / "adapter_config.json").write_text('{"peft_type": "LORA"}\n')
            (d / "adapter_model.safetensors").write_bytes(f"the weights of {word}\n".encode() * 100)
            (d / "neuralsurgeon.json").write_text(json.dumps({"base_id": BASE, "ok": True}) + "\n")
            adapters[checks.adapter_id(d, BASE)] = (word, d)
            small = (d / "adapter_config.json").resolve()
            st = small.stat()
            known[f"{small}|{st.st_size}|{st.st_mtime_ns}"] = sha256(small)
        if known:
            cache = self.world / "home" / "cache" / "filehash.json"
            cache.parent.mkdir()
            cache.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
        return adapters

    def reference(self, process):
        if process.wait(300):
            raise Doubt("the uninterrupted training without NeuralSurgeon failed")
        notes = [json.loads(line) for line in (self.folder / "logs" / "reference.jsonl").read_text().splitlines()]
        self.right["steps"].update({n["trained"]: n for n in notes if "trained" in n})
        self.right["ended"] = next(n["ended"] for n in notes if "ended" in n)
        self.right["lost"] = {n["lost"]: n["rates"] for n in notes if "lost" in n}

    # ------------------------------------------------------------ the run

    def run(self):
        started = time.monotonic()
        doubts, self.right = [], {"steps": {}}
        trains = any(k in w for w in self.scenario["workload"] for k in ("train", "resume"))
        reference = None
        if trains:
            order = self.order(0, "reference", {}, gated=False)
            reference = self.spawn(order, self.folder / "logs" / "reference.txt")
        coordinator, watcher = self.parts
        self.watcher = w = watcher(self.scenario, self.version, self.world, self.make_adapters(), self.right)
        self.coordinator = c = coordinator(
            self.scenario, self.version, self.world, self.folder, self.start, w, self.tick
        )
        w.now, w.clock = (lambda: c.now), (lambda: EPOCH + int(c.now * c.tick))
        try:
            if reference:
                self.reference(reference)
            c.run()
        except Doubt as e:
            doubts.append(str(e))
        finally:
            if reference and reference.poll() is None:
                reference.kill()
            c.close()
        doubts += self.doubts()
        return self.write(doubts, time.monotonic() - started)

    def doubts(self):
        out = []
        for s in self.coordinator.strikes:
            out.append(f"fault {s['number_of']} ({s['kind']}) did not strike")
        for r in self.coordinator.rooms:
            out.append(f"the disk of fault {r['number_of']} never had room again")
        c, w = self.coordinator, self.watcher
        out += witness.doubts(self.scenario["faults"], c.struck, w.commands, c.steps, w.log)
        out += went_on(w.commands)
        if most := self.queue_bytes():
            long, sizes = self.scenario["cluster"]["queue"], sorted(filter(None, self.watcher.batches[1:]))
            if sum(sizes[-long:]) > most or sum(sizes[: long + 1]) <= most:
                out.append(f"{most} bytes are not always {long} batches, so the queue was not as long as was said")
        if self.watcher.differs:
            out.append(self.watcher.differs)
        return out

    def write(self, doubts, elapsed):
        c, w = self.coordinator, self.watcher
        name = f"{self.scenario['name']}-{self.info['revision'][:7]}-run-{self.number}"
        outcome = w.outcome(len(self.scenario["workload"]))
        results = {check: w.result(i) for i, check in enumerate(checks.CHECKS)}
        not_struck = len(c.strikes) + len(c.rooms)
        shown = dict.fromkeys(checks.CHECKS, "not_observable") if doubts else results
        observation = {
            "schema": "chronos-observation/1",
            "evidence_class": "implementation test (NeuralSurgeon, local host)",
            "name": name,
            "system": {"name": "neuralsurgeon", "revision": self.info["revision"]},
            "harness": {"name": "neuralsurgeon tests/chronos-run", "revision": harness_revision()},
            "scenario": {"file": self.scenario["file"], "sha256": self.scenario["sha256"]},
            "time_mapping": TIME.format(c.tick),
            "injected": [say(s) for s in c.struck],
            "runs": [
                {
                    "run": self.number,
                    "outcome": None if doubts else outcome,
                    "properties": shown,
                    "measurements": {} if doubts else w.measurements(not_struck),
                }
            ],
            "volatile": {
                "run_status": "inconclusive" if doubts else "success",
                "inconclusive_because": doubts,
                "outcome_seen": outcome,
                "violations": {k: v for k, v in w.failed.items() if v},
                # That of `neuralsurgeon analyze` itself, where the process of this harness ends with 1.
                "exit_statuses": {str(p.number): getattr(p, "own_status", p.status) for p in c.processes},
                "ticks": c.now,
                "elapsed_ms": int(elapsed * 1000),
                "host": {
                    "system": platform.platform(),
                    "python": platform.python_version(),
                    "torch": self.info["torch"],
                },
                # The names are those of Chronos's campaigns. The program is Python: see `digests`.
                "binary": {
                    "binary_sha256": self.info["source_sha256"],
                    "archive_sha256": self.info["archive_sha256"],
                },
                "gate_sha256": self.info["gate_sha256"],
            },
        }
        (self.folder / "observation.json").write_text(json.dumps(observation, indent=1) + "\n")
        record = {
            "steps": [" ".join(map(str, s)) for s in c.steps],
            "struck": c.struck,
            "calls": [" ".join(map(str, x)) for x in w.log],
            "observed": dict(zip(checks.CHECKS, w.saw)),
        }
        (self.folder / "record.json").write_text(json.dumps(record, indent=1) + "\n")
        (self.folder / "shared").unlink()
        return observation


def went_on(commands):
    """Trainings that did not end where their scenario ends them."""
    ends = {n: p.args["end"]["after"] for n, p in commands.items() if p.args.get("end")}
    return [
        f"command {n} trained on after step {after}, where its scenario ends it"
        for n, after in ends.items()
        if after in commands[n].trained and max(commands[n].trained) > after
    ]


def say(s):
    how = f" for {s['ticks']} ticks" if s["kind"] == "pause" else ""
    return f"{s['kind']}{how} {s['when']} {s['step']} {s['number']} of command {s['command']} at tick {s['tick']}"


def unlike(run, known):
    """What is not as in known.json."""
    out = []
    if run["outcome"] != known["outcome"]:
        out.append(f"the outcome was {known['outcome']}")
    for check, result in run["properties"].items():
        was = next((r for r in ("pass", "fail") if check[:2] in known[r].split()), "not_exercised")
        if result != was:
            out.append(f"{check[:2]} was {was} and is {result}")
    for name, n in run["measurements"].items():
        if n != known["measurements"].get(name, 0):
            out.append(f"{name} was {known['measurements'].get(name, 0)} and is {n}")
    return out


REVISION = []


def harness_revision():
    if not REVISION:
        changed = git("status", "--porcelain", "--", ".")
        REVISION.append(git("log", "-1", "--format=%H", "--", ".") + ("-changed" if changed else ""))
    return REVISION[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--scenarios", type=Path, default=HERE / "scenarios")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--tick", type=float, help="seconds a tick takes on the processes' clock")
    parser.add_argument(
        "--known", action="store_true", help="what known.json has for this commit; another result is an error"
    )
    parser.add_argument("--any-pin", action="store_true", help="also scenarios that name another commit's model")
    a = parser.parse_args()
    build, out = a.build.resolve(), a.out.resolve()
    revision = revision_of(build)
    files = sorted(a.scenarios.glob("*.json"))
    if unknown := set(a.names) - {f.stem for f in files}:
        raise SystemExit(f"no such scenario: {', '.join(sorted(unknown))}")
    known = json.loads((HERE / "known.json").read_text())[revision[:7]] if a.known else {}
    names = a.names or known
    if a.known and (other := set(names) - set(known)):
        raise SystemExit(f"not known at {revision[:7]}: {', '.join(sorted(other))}")
    todo = [load(f) for f in files if not names or f.stem in names]
    todo = [s for s in todo if a.any_pin or a.known or revision.startswith(s["pin"])]
    if not todo:
        raise SystemExit("nothing to run")
    out.mkdir(parents=True, exist_ok=True)

    def one(job):
        scenario, number = job
        folder = out / f"{Path(scenario['file']).stem}-{number}"
        if folder.exists():
            shutil.rmtree(folder)
        return scenario, number, Run(build, scenario, number, folder, tick=a.tick).run()

    bad, firsts = 0, {}
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        for scenario, number, o in pool.map(one, [(s, n) for s in todo for n in range(1, a.runs + 1)]):
            v = o["volatile"]
            bad += v["run_status"] != "success"
            failed = " ".join(k.split("-")[0] for k, r in o["runs"][0]["properties"].items() if r == "fail")
            print(
                f"{Path(scenario['file']).stem} {number}: {v['run_status']} {v['outcome_seen']} fails: {failed or '-'}"
            )
            for why in v["inconclusive_because"]:
                print(f"    {why}")
            name, seen = Path(scenario["file"]).stem, o["runs"][0]
            # One thread runs at a time, so each run of a scenario has the same steps in the same order.
            steps = json.loads((out / f"{name}-{number}" / "record.json").read_text())["steps"]
            this = {"steps": steps, **{k: v for k, v in seen.items() if k != "run"}}
            other = [k for k, v in firsts.setdefault(name, this).items() if v != this[k]]
            if other:
                bad += 1
                print(f"    not as in run 1: {', '.join(other)}")
            if known and (other := unlike(seen, known[name])):
                bad += 1
                print(f"    not as known: {'; '.join(other)}")
            sys.stdout.flush()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

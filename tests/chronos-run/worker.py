"""One command of a scenario, as a process of its own: what a user's script or terminal would do with NeuralSurgeon.

    worker.py ORDER.json          (started by harness.py, with gate.c loaded)

It trains, resumes, analyzes, hashes, registers or judges. NeuralSurgeon is imported from the pinned commit and is not
changed. `sys.monitoring` tells this process when one of the functions named in `watch` starts, and `gate_say` then
holds the thread there until the coordinator lets it go on. Files are held in the same way by gate.c.

A few settings of `RunWriter` that `inspect()` does not pass on are set on the object: see `settle`.
"""

import contextlib
import ctypes
import hashlib
import json
import sys
import traceback
import warnings
from pathlib import Path

ORDER = json.loads(Path(sys.argv[1]).read_text())
VERB, ARGS, SET = ORDER["verb"], ORDER["args"], ORDER["settings"]
WORLD = Path(ORDER["world"])
RUNS, HOME = WORLD / "runs", WORLD / "home"
BASE = "bm_0000000000000000"
_say = ctypes.CDLL(None).gate_say if ORDER["gated"] else None


def say(*words):
    if _say:
        _say("\t".join(map(str, words)).encode())


def step(name, number=1):
    """A step that touches no file: the thread is held here."""
    say("step", name, number)


def note(**what):
    if _say:
        say("note", json.dumps(what))
    else:
        with open(ORDER["notes"], "a") as f:
            f.write(json.dumps(what) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()[:16]


# ---------------------------------------------------------------- what is watched


def watch():
    """Holds a thread when one of NeuralSurgeon's functions starts. Nothing of it is replaced."""
    import queue
    import shutil
    import threading

    from neuralsurgeon import analysis, cli, distributed, recorder, store
    from neuralsurgeon.tune import adapters, registry

    mon, tool = sys.monitoring, 4
    mon.use_tool_id(tool, "chronos-run")
    writer, session = store.RunWriter, recorder.Session
    events = {"snapshot", "snapshot_failed", "dropped_records"}
    count = {}

    def nth(name):
        count[name] = count.get(name, 0) + 1
        return count[name]

    def under(frame, *codes):
        while frame := frame.f_back:
            if frame.f_code in codes:
                return frame.f_code
        return None

    def flush(f):
        w = f.f_locals["self"]
        if w._pending_steps:
            step("queue-batch", w._part)

    def put(f):
        if f.f_back.f_code in (writer.flush.__code__, writer.close.__code__):
            if f.f_locals["item"] is not None:
                note(batch=f.f_locals["item"][-1])
            say("queue", "put")

    def get(f):
        if f.f_back.f_code is writer._worker.__code__:
            say("queue", "get")

    def join(f):
        if f.f_back.f_code is writer.close.__code__:
            step("join")

    def add_event(f):
        if f.f_locals["type_"] in events:
            step("append-event", f.f_locals["step"])

    def write_events(f):
        if f.f_back.f_code is writer.close.__code__:
            step("close-events")

    def flush_state(f):
        if f.f_locals["self"]._pending_extra is not None:
            step("open-state", f.f_locals["self"]._pending_extra[0])

    def file_hash(f):
        # The digest of the small file beside the weights is known from the start: see harness.py.
        if Path(f.f_locals["path"]).name.startswith("adapter_model"):
            step("read-cache", 1)

    def get_record(f):
        if f.f_back.f_code is adapters.register.__code__:
            step("read-record", 1)

    def rmtree(f):
        if f.f_back.f_code is adapters.register.__code__:
            step("clear-copy" if str(f.f_locals["path"]).endswith(".tmp") else "remove-files")

    def status(f):
        if f.f_back.f_code is not cli._cmd_analyze.__code__:
            step("read-status", nth("read-status"))
        else:  # the command itself looks, before the analysis and after it
            step("read-status", 3 + nth("the command's look"))

    def os_lock(f):
        number = 1 if under(f, registry.Registry.file_hash.__code__) else 2
        step("lock" if f.f_locals["on"] else "unlock", number)

    starts = {
        distributed.setup: lambda f: ORDER["version"] == "found" and step("pick-name"),
        writer.flush: flush,
        writer._worker: lambda f: say("writer", "start"),
        writer.add_event: add_event,
        queue.Queue.put: put,
        queue.Queue.get: get,
        threading.Thread.join: join,
        session._flush_extra_state: flush_state,
        session.close: lambda f: say("closing"),
        analysis.analyze: lambda f: step("analyze", nth("analyze")),
        shutil.rmtree: rmtree,
        registry.Registry.file_hash: file_hash,
        registry.Registry.get: get_record,
        registry.Registry.put: lambda f: step("read-record", 2),
        registry.Registry.list: lambda f: step("read-versions"),
    }
    if ORDER["version"] != "found":
        starts[store.claim_dir] = lambda f: step("claim-dir")
        starts[writer._write_events] = write_events
        starts[registry._os_lock] = os_lock
    if ORDER["version"] in ("settled", "kept"):
        starts[analysis._status] = status
    on_start = {fn.__code__: do for fn, do in starts.items()}

    def started(code, _):
        on_start[code](sys._getframe(1))

    mon.register_callback(tool, mon.events.PY_START, started)
    mon.register_callback(tool, mon.events.PY_RETURN, lambda code, *_: say("writer", "end"))
    mon.set_events(tool, 0)
    for code in on_start:
        mon.set_local_events(tool, code, mon.events.PY_START)
    code = writer._worker.__code__
    mon.set_local_events(tool, code, mon.events.PY_START | mon.events.PY_RETURN)


# ---------------------------------------------------------------- the training


class Interrupt:
    """Ctrl-C within scheduler.step(): it has counted the call and not yet set the rate."""

    now = False


def training():
    """The model, the optimizer and the scheduler of every training. The same seed gives the same ones."""
    import random

    import numpy
    import torch

    # A snapshot has the state of these two as well. Without a seed its length would be another one each time.
    random.seed(20261228)
    numpy.random.seed(20261228)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261228)
    nn, sched = torch.nn, torch.optim.lr_scheduler
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Dropout(0.1), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
    kind, args = {
        "none": (None, {}),
        "cosine": (sched.CosineAnnealingLR, {"T_max": SET["steps"]}),
        "step": (sched.StepLR, {"step_size": SET.get("every", 1), "gamma": 0.5}),
        "lambda": (sched.LambdaLR, {"lr_lambda": rate}),
    }[SET["scheduler"]]
    if kind is None:
        return model, opt, None

    class Scheduler(kind):
        def get_lr(self):
            if Interrupt.now:
                raise KeyboardInterrupt
            return super().get_lr()

    return model, opt, Scheduler(opt, **args)


def rate(epoch):
    return 1 / (1 + 0.1 * epoch)


def weights(model):
    return sha(b"".join(p.detach().numpy().tobytes() for p in model.parameters()))


def loop(model, opt, sched, first, end, surgery=None, session=None):
    """The user's training loop. The batch, and nothing else, depends on the number of the step."""
    import torch

    at = {}

    def before_step(*_):
        # Registered after NeuralSurgeon's own hook: what that one writes is on the disk by now.
        k = at["step"]
        step("optimizer-step", k)
        note(trained=k, rate=opt.param_groups[0]["lr"].hex(), random=at["random"], weights=weights(model))

    opt.register_step_pre_hook(before_step)

    def forward(k):
        x = torch.randn(32, 4, generator=torch.Generator().manual_seed(k))
        loss = ((model(x) - x.sum(1, keepdim=True)) ** 2).mean()
        return loss * float("nan") if k == SET.get("bad_step") else loss

    model.train()
    for k in range(first, SET["steps"]):
        at.update(step=k, random=sha(torch.get_rng_state().numpy().tobytes()))
        last = end and k == end["after"]
        opt.zero_grad()
        forward(k).backward()
        if k == SET.get("bad_step"):
            opt.zero_grad(set_to_none=False)  # the loop does not learn from a loss that is no number
        if last and end["by"] == "stop":
            surgery.send(session.path, {"op": "stop"}, wait=False)
        opt.step()
        if last and end["by"] == "error":
            raise RuntimeError("an error in the user's own code")
        if last and end["by"] == "break":
            break
        if last and end["by"] == "late-error":
            forward(k + 1)
            raise RuntimeError("an error in the user's own code, one forward pass later")
        if sched is not None:
            Interrupt.now = bool(last and end["by"] == "interrupt")
            step("scheduler-step", k)
            sched.step()


def settle(session, batch_bytes):
    """What `inspect()` does not pass on: no flush by the clock, how much may wait in the queue, and a look for commands
    before every step, however short a tick is. Else a `stop` is not seen for a quarter of a second."""
    w = session._writer
    w.flush_secs = 0
    if batch_bytes:
        w.max_pending_bytes = batch_bytes
    session.surgeon.poll_interval = 0


def record(model, opt, sched, first=0):
    import neuralsurgeon as ns
    from neuralsurgeon import surgery

    end = ARGS.get("end")
    most = {"max_steps": end["after"] + 1} if end and end["by"] == "max-steps" else {}
    session = ns.inspect(
        model,
        opt,
        run=ARGS["run"],
        runs_dir=RUNS,
        flush_every=SET["flush_every"],
        snapshot_every=SET["snapshot_every"] or None,
        keep_snapshots=SET["keep_snapshots"],
        state={"scheduler": sched} if sched is not None else None,
        start_step=first,
        meta={"chronos_command": ORDER["command"]},
        **most,
    )
    with session as s:
        settle(s, ORDER.get("queue_bytes"))
        loop(model, opt, sched, first, end, surgery, s)


def train():
    record(*training())


def resume():
    from neuralsurgeon.store import Run

    model, opt, sched = training()
    step("list-snapshots")
    said = []

    def show(message, *_, **__):
        said.append(str(message))
        note(warning=str(message))  # at once: this process may be killed before it has loaded anything

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show
        try:
            snap = Run(RUNS / ARGS["from"]).load_snapshot(
                ARGS.get("step"),
                model=model,
                optimizers=opt,
                state={"scheduler": sched} if sched is not None else None,
            )
        finally:
            note(warnings=said)
    note(loaded=snap["step"], weights=weights(model))
    record(model, opt, sched, snap["step"] + 1)


def reference():
    """The same training, uninterrupted and without NeuralSurgeon."""
    model, opt, sched = training()
    loop(model, opt, sched, 0, None)
    note(ended=weights(model))
    if sched is not None:
        for n in range(1, SET["steps"]):
            note(lost=n, rates=without_call(n))


def without_call(lost):
    """The learning rate of each step, if this call of the scheduler counts and changes nothing: Ctrl-C within it."""
    _, opt, sched = training()
    rates = []
    for call in range(1, SET["steps"] + 1):
        rates.append(opt.param_groups[0]["lr"].hex())
        opt.step()
        Interrupt.now = call == lost
        with contextlib.suppress(KeyboardInterrupt):
            sched.step()
    Interrupt.now = False
    return rates


# ---------------------------------------------------------------- the other commands


def analyze():
    """`neuralsurgeon analyze RUN`"""
    from neuralsurgeon.cli import main

    code = main(["analyze", str(RUNS / ARGS["run"])])
    if code:
        note(status=code)
        raise SystemExit(1)  # the scenario only says that it failed; its own status is in the observation


def adapter():
    return Path(ORDER["adapters"]) / ARGS["adapter"]


def hash_():
    from neuralsurgeon.tune.adapters import adapter_hash
    from neuralsurgeon.tune.registry import Registry

    adapter_hash(adapter(), BASE, Registry(HOME))


def register():
    from neuralsurgeon.tune.adapters import register
    from neuralsurgeon.tune.registry import Registry

    r = register(adapter(), name=ARGS.get("name"), registry=Registry(HOME))
    note(registered={k: r[k] for k in ("id", "name", "version")})


def judge():
    """This harness's own reading of the rule by which IntelligenceOS judges a run. It is not IntelligenceOS."""
    run = RUNS / ARGS["run"]
    step("read-meta")
    status = json.loads((run / "meta.json").read_text())["status"]
    step("read-findings")
    try:
        found = json.loads((run / "findings.json").read_text())
    except FileNotFoundError:
        found = None
    serious = [f for f in found or () if f["severity"] in ("warning", "error")]
    if status == "error":
        verdict = "failed"
    elif found is None:
        verdict = "inconclusive"
    elif serious:
        verdict = "failed"
    else:
        verdict = "passed" if status == "ok" else "inconclusive"
    note(judged=verdict)


COMMANDS = {
    "train": train,
    "resume": resume,
    "reference": reference,
    "analyze": analyze,
    "hash": hash_,
    "register": register,
    "judge": judge,
}


def main():
    if VERB != "judge":
        import torch  # noqa: F401

    if VERB not in ("judge", "reference"):
        watch()
        import neuralsurgeon

        source = str(Path(neuralsurgeon.__file__).resolve().parent.parent)
        if source != ORDER["source"]:
            raise SystemExit(f"neuralsurgeon was imported from {source}")
    say("ready")
    code = 0
    try:
        COMMANDS[VERB]()
    except SystemExit as e:
        code = e.code
    except BaseException as e:
        traceback.print_exc()
        note(raised=repr(e))
        code = 1  # Python's own status after Ctrl-C is 130; the scenario only says that it failed
    sys.stdout.flush()
    sys.stderr.flush()
    step("exit")
    sys.exit(code)


main()

"""Whether each fault struck where the scenario says.

The coordinator places faults by its own reading of what a thread asks (`Coordinator.meaning`). If that reading is
wrong, a fault lands elsewhere and the run looks as good as any. So the place is looked up again here, from other
evidence: the words with which the thread itself asked, what gate.c wrote to the log, what lay on the disk while every
process was held, and which step the training loop had reached. A run in which this does not agree does not count.
"""

import errno
import json
import re

TEMPORARY = r"(\.\d+-[0-9a-f]{8})?\.tmp"
RUN = r"runs/[^/]+/"
COPY = r"home/registry/adapter_files/ad_[0-9a-f]+"
FILES = {
    "meta": RUN + r"meta\.json",
    "final-meta": RUN + r"meta\.json",
    "snapshot": RUN + r"snapshots/step-{:07d}\.pt",
    "state": RUN + r"snapshots/state-{:07d}\.pt",
    "stats": RUN + r"stats/part-{:05d}\.parquet",
    "scalars": RUN + r"scalars/part-{:05d}\.parquet",
    "findings": RUN + r"findings\.json",
    "tensors": RUN + r"tensors\.json",
    "cache": r"home/cache/filehash\.json",
    "record": r"home/registry/adapters/ad_[0-9a-f]+\.json",
}
# Steps that are one call, and not one of the three steps of writing a file.
CALLS = {
    "make-dir": ("mkdir", r"runs(/[^/]+)*"),
    "load-snapshot": ("read", FILES["snapshot"]),
    "load-state": ("read", FILES["state"]),
    "remove-snapshot": ("unlink", FILES["snapshot"]),
    "remove-state": ("unlink", FILES["state"]),
    "remove-findings": ("unlink", FILES["findings"]),
    "remove-heartbeat": ("unlink", RUN + r"control/live\.json"),
    "heartbeat": ("open", RUN + r"control/live\.json" + TEMPORARY),
    "make-copy": ("mkdir", COPY + r"\.tmp"),
    "fill-copy": ("open", COPY + r"\.tmp/.+"),
    "rename-copy": ("rename", COPY + r"\.tmp"),
}
# The last step that the loop has done when it comes to step n of these.
REACHED = {
    "optimizer-step": -1,
    "scheduler-step": 0,
    "open-snapshot": 0,
    "write-snapshot": 0,
    "rename-snapshot": 0,
    "append-event": 0,
    "open-state": 0,
    "write-state": 0,
    "rename-state": 0,
    "open-final-meta": -1,
    "write-final-meta": -1,
    "rename-final-meta": -1,
}


def named(pattern, number=None):
    """The names of a kind of file: that of this number, or without one those of all."""
    of = (lambda m: rf"\d{{{m[1]}}}") if number is None else (lambda m: str(number).zfill(int(m[1])))
    return re.compile(re.sub(r"\{:(\d+)d\}", of, pattern))


def file_of(step):
    """("write", "record") for write-record, and None for a step that does not write a file."""
    call, _, name = step.partition("-")
    return (call, name) if call in ("open", "write", "rename") and name in FILES else None


def asks(words, step, number):
    """Whether a thread that asks with these words is at this step."""
    if words[0] == "step":
        return words[1:] == [step, str(number)]
    if file := file_of(step):
        call, pattern = file[0], FILES[file[1]] + TEMPORARY
    elif step in CALLS:
        call, pattern = CALLS[step]
    elif step == "read-cache":
        call, pattern = "read", FILES["cache"]
    else:
        return False
    return words[0] == call and named(pattern, number).fullmatch(words[1]) is not None


def is_step(words):
    """Whether a thread that asks with these words is at a step at all, and not within one."""
    if words[0] in ("step", "queue", "writer"):
        return True
    # Most heartbeats come within a step of the training. The one that is a step follows the rename of tensors.json.
    calls = [("read", FILES["cache"]), *(call for step, call in CALLS.items() if step != "heartbeat")]
    calls += [(call, FILES[name] + TEMPORARY) for call in ("open", "write", "rename") for name in FILES]
    return any(words[0] == call and named(pattern).fullmatch(words[1]) for call, pattern in calls)


def last_event(path):
    """The step of the last line of events.jsonl; None if there is none or it is not whole."""
    try:
        return json.loads(path.read_text().splitlines()[-1])["step"]
    except (OSError, IndexError, ValueError):
        return None


def on_disk(world, strike):
    """What there is of the file that the step writes: {name: [size, whether it is whole]}."""
    from checks import whole

    if strike["step"] == "append-event":
        found = sorted(world.glob("runs/*/events.jsonl"))
        return {str(f.relative_to(world)): [f.stat().st_size, last_event(f)] for f in found}
    if not (file := file_of(strike["step"])):
        return {}
    pattern = named(FILES[file[1]] + f"({TEMPORARY})?", strike["number"])
    out = {}
    for path in sorted(world.rglob("*")):
        name = str(path.relative_to(world))
        if path.is_file() and pattern.fullmatch(name):
            final = path.with_name(re.sub(TEMPORARY + "$", "", path.name))
            out[name] = [path.stat().st_size, whole(path, final.suffix)]
    return out


def look(world, process, thread, strike, log):
    """Taken while every process is held, right before the fault."""
    return dict(
        strike,
        asks=thread.asks,
        asked=thread.asked,
        last_trained=max(process.trained, default=None),
        starts_at=process.first,
        disk=on_disk(world, strike),
        calls=len(log),
    )


def writing(strike, log):
    """The state of the file that this step writes: from the calls of this command, and from the disk."""
    call, name = file_of(strike["step"])
    order = ["", "open", "write", "rename"]
    done = order.index(call) - (strike["when"] == "before")
    pattern = named(FILES[name] + TEMPORARY, strike["number"])
    calls = [x for x in log[: strike["calls"]] if pattern.fullmatch(x[3]) and x[2] in order]
    # A write that found no room is the end of this file: the program takes it away and does not rename it.
    no_room = [x for x in calls if x[2] == "write" and x[5] == errno.ENOSPC]
    mine = [x for x in calls if x[0] == strike["command"] and (not x[5] or x in no_room)]
    last = mine[-1][2] if mine else ""
    failed = bool(mine) and mine[-1] in no_room
    if last != order[done] and not (done == 0 and (last == "rename" or failed)):
        return f"the last thing it did to its {name} was {last or 'nothing'}"
    if any(x[0] != strike["command"] for x in calls):
        return None  # two commands write one file here: what is on the disk is not one command's
    temporary = [v for k, v in strike["disk"].items() if k.endswith(".tmp")]
    final = [v for k, v in strike["disk"].items() if not k.endswith(".tmp")]
    if failed and done == 2:
        # It may be there still: its removal is the next call.
        return f"there is something in the temporary {name}" if any(v[0] for v in temporary) else None
    if done == 0 and temporary:
        return f"there is a temporary {name} already"
    if done == 1 and [v[0] for v in temporary] != [0]:
        return f"there is no empty temporary {name}"
    if done == 2 and [v[1] for v in temporary] != [True]:
        return f"there is no complete temporary {name}"
    if done == 3 and (temporary or [v[1] for v in final] != [True]):
        return f"the {name} is not there under its name"
    return None


def no_event(strike, log):
    """The event is on the disk, or there was no room for it."""
    mine = [x for x in log[: strike["calls"]] if x[0] == strike["command"] and x[3].endswith("/events.jsonl")]
    wrote = [x for x in mine if x[2] == "write"]
    if wrote and wrote[-1][5] == errno.ENOSPC:
        return None
    if not wrote or strike["disk"].get(wrote[-1][3], [0, None])[1] != strike["number"]:
        return "the event is not the last in events.jsonl"
    return None


def no_heartbeat(strike, log):
    """It has its name, or there was no room for it."""
    mine = [x for x in log[: strike["calls"]] if x[0] == strike["command"] and "/control/live.json" in x[3]]
    if mine and (mine[-1][2:3] == ("rename",) or any(x[5] == errno.ENOSPC for x in mine[-2:])):
        return None
    return "the heartbeat was not over"


def not_the_last(strike, steps, log):
    """Most heartbeats are part of a step of the training. The one that is a step comes when the writing thread is done,
    and right after tensors.json."""
    mine = [x for x in log[: strike["calls"]] if x[0] == strike["command"] and x[2] in ("open", "write", "rename")]
    others = [x[3] for x in mine if "/control/live.json" not in x[3]]
    joined = any(s[3:5] == (strike["command"], "join") for s in steps[: strike["done"]])
    if joined and others and named(FILES["tensors"] + TEMPORARY).fullmatch(others[-1]):
        return None
    return "it was not the last heartbeat of the run"


def place(strike, steps, log):
    """Why this strike was not where the scenario says; None if it was."""
    before = strike["when"] == "before"
    words = strike["asks"] if before else strike["asked"]
    if not asks(words, strike["step"], strike["number"]):
        return f"the thread was at {' '.join(words)}"
    if strike["step"] == "heartbeat" and (why := not_the_last(strike, steps, log)):
        return why
    reached = REACHED.get(strike["step"])
    if reached is not None:
        last, wanted = strike["last_trained"], strike["number"] + reached
        if strike["step"] == "optimizer-step" and not before:
            wanted += 1
        if (strike["starts_at"] - 1 if last is None else last) != wanted:
            return f"the loop had done step {last}"
    if file_of(strike["step"]):
        return writing(strike, log)
    if before:
        return None
    if words[0] == "step":
        if not is_step(strike["asks"]):
            return f"the step was not over: the thread was at {' '.join(strike['asks'])}"
        mine = [x for x in log[: strike["calls"]] if x[0] == strike["command"] and not x[5]]
        if strike["step"] == "claim-dir" and not any(
            x[2] == "mkdir" and re.fullmatch(r"runs/[^/]+", x[3]) for x in mine
        ):
            return "it had made no run directory"
        if strike["step"] == "append-event" and (why := no_event(strike, log)):
            return why
    if strike["step"] == "heartbeat" and (why := no_heartbeat(strike, log)):
        return why
    if strike["step"] in CALLS:
        call, pattern = CALLS[strike["step"]]
        # What is not there is removed too.
        fine = (0, errno.ENOENT) if call == "unlink" else (0,)
        mine = [x for x in log[: strike["calls"]] if x[0] == strike["command"] and x[2] == call and x[5] in fine]
        if not mine or not named(pattern, strike["number"]).fullmatch(mine[-1][3]):
            return f"no {call} was done"
    return None


def effect(strike, commands, steps, log):
    """Why this strike did not do what a fault of its kind does; None if it did."""
    later = [x for x in log[strike["calls"] :] if x[0] == strike["command"]]
    p = commands[strike["command"]]
    if strike["kind"] == "kill":
        if p.status != -9:
            return f"the process ended with {p.status}"
        if later:
            return "the process went on"
    if strike["kind"] == "pause":
        mine = [s for s in steps if s[3] == strike["command"] and s[2] == strike["thread"] and s[0] >= strike["tick"]]
        if mine and mine[0][0] < strike["tick"] + strike["ticks"]:
            return f"the thread went on at tick {mine[0][0]}"
    return None


def due(strike, fault, struck, steps):
    """Whether the fault was due, and the step had not come before at a time at which it was."""
    if strike["tick"] < fault["at"]:
        return f"it was tick {strike['tick']}, and the fault is due at tick {fault['at']}"
    if strike["kind"] == "room":
        # From the step after the one at which the disk was full.
        full = next(s["done"] for s in struck if s["fault"] == strike["fault"] and s["kind"] == "full")
        number = fault.get("until_number")
        for tick, node, _, _, step, n in steps[full + 1 : strike["done"]]:
            if node == strike["node"] and step == strike["step"] and number in (None, n):
                return f"the thread was at this step at tick {tick} already"
        return None
    if any(
        (s["step"], s["number"]) == (strike["step"], strike["number"]) for s in struck if s["fault"] < strike["fault"]
    ):
        return None
    name, number = strike["step"], fault.get("number")
    for i, (tick, node, thread, command, step, n) in enumerate(steps[: strike["done"]]):
        own = strike["when"] == "after" and (tick, n) == (strike["tick"], strike["number"])
        if strike["when"] == "after" and not own:
            # A lock that another process had: the thread comes to the same step again, so it was not done.
            then = next((s for s in steps[i + 1 : strike["done"]] if (s[2], s[3]) == (thread, command)), None)
            own = then is not None and then[4:] == (step, n)
        if node == strike["node"] and tick >= fault["at"] and step == name and number in (None, n) and not own:
            return f"the thread was at this step at tick {tick} already"
    return None


def room(struck, log):
    """The disk was full from the strikes that say so until those that say otherwise, and at no other time."""
    full, at = False, {s["calls"]: s["kind"] == "full" for s in struck if s["kind"] in ("full", "room")}
    for i, (_, _, call, name, _, error) in enumerate(log):
        full = at.get(i, full)
        if call == "write" and (error == errno.ENOSPC) != full:
            return f"the disk was {'full' if full else 'not full'}, and the write to {name} did not say so"
    return None


def told(strike, fault):
    """The strike with the place that the scenario names, whatever the coordinator says of it."""
    if strike["kind"] == "room":
        when, step, number = "before", fault["until"], fault.get("until_number")
    else:
        when = "after" if "after" in fault else "before"
        step, number = fault[when], fault.get("number")
    return dict(strike, when=when, step=step, number=strike["number"] if number is None else number)


def doubts(faults, struck, commands, steps, log):
    out = []
    struck = [told(s, faults[s["fault"] - 1]) for s in struck]
    for s in struck:
        about = f"fault {s['fault']} ({s['kind']} {s['when']} {s['step']} {s['number']})"
        fault = faults[s["fault"] - 1]
        why = [place(s, steps, log), effect(s, commands, steps, log), due(s, fault, struck, steps)]
        out += [f"{about}: {w}" for w in why if w]
    if why := room(struck, log):
        out.append(why)
    return out

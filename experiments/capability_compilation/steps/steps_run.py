"""The new pilot in small steps (`../STEPS_REGISTRATION.md`). What is already there is not asked for again.

    python steps_run.py practice OUT   steps 1 to 4 on the tool hire, with the second round if it is needed
    python steps_run.py compile OUT    steps 1 to 4 on the other three, with the setting that practice has found
    python steps_run.py ask OUT        `strong-reader` and `direct`
    python steps_run.py play OUT       `compiled`, `compiled-without-model`, `reference` on all messages
    python steps_run.py free OUT       the 4B on ten messages of each business

Every reply is kept in OUT/BUSINESS/calls, failed ones too. As root, because programs get a user of their own.
It says on the screen only whether a reply was cut, whether it has the format, and how long it was.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "benchmarks/capability_compilation/pilot"
sys.path[:0] = [str(HERE), str(HERE.parent / "pilot"), str(HERE.parents[1] / "weight_space/studies/wsp2")]
import ncc_program  # noqa: E402
import ncc_prompts as old  # noqa: E402
import steps_prompts as say  # noqa: E402
import wsp2_run  # noqa: E402
from ncc_business import TYPES, code_of, last_object, same, wrong_answer, wrong_fields  # noqa: E402

Json = dict[str, Any]
Ask = Callable[[str], str]
MOST_TOKENS = 1_500_000
LIMIT = {"fields": 16_000, "rules": 16_000, "frame": 16_000, "plan": 6_000, "part": 12_000}
LIMIT |= {"strong": 20_000, "direct": 16_000}
PRACTICE = "tools"
ARMS = {"compiled": True, "compiled-without-model": False}
MOST_PARTS, MOST_CORRECTIONS, TEN = 4, 2, 10


def call(text: str, limit: int, effort: str) -> Json:
    """`wsp2_run.call` with the effort as a choice: one new conversation, no tools, from an empty folder."""
    env = {k: v for k, v in os.environ.items() if k not in wsp2_run.HIDE}
    env |= {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(limit)}
    command = [
        "claude", "-p", "--model", wsp2_run.MODEL, "--effort", effort, "--tools", "",
        "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--max-turns", "1",
        "--system-prompt", old.SYSTEM, "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        "--no-session-persistence",
    ]  # fmt: skip
    folder = Path(tempfile.gettempdir()) / "empty-room"
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    began = time.time()
    pipe = subprocess.PIPE
    with subprocess.Popen(
        command, stdin=pipe, stdout=pipe, stderr=subprocess.DEVNULL, text=True, env=env, cwd=folder
    ) as p:
        clock = threading.Timer(900, p.kill)
        clock.start()
        try:
            assert p.stdin and p.stdout
            p.stdin.write(text)
            p.stdin.close()
            out = wsp2_run.read(p.stdout, p.kill)
        except BrokenPipeError:
            out = wsp2_run.read([], p.kill) | {"why": "the program ended before it read the question"}
        finally:
            clock.cancel()
            if p.poll() is None and out["status"] != "replied":
                p.kill()
    names = {m: "writer model" if m.startswith(wsp2_run.MODEL) else "ANOTHER MODEL" for m in out["models"]}
    out["models"] = sorted(set(names.values()))  # the records name no model
    return out | {"seconds": round(time.time() - began), "limit": limit, "effort": effort}


def keep(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    part.rename(path)


def spent(out: Path) -> int:
    """All tokens so far. A try that is running, or was broken off, stands there with its whole limit."""
    calls = [json.loads(p.read_text()) for p in out.glob("*/calls/*.json")]
    return sum(max(t["tokens"], t.get("charged", 0)) for c in calls for t in c["tries"])


LOCK = threading.Lock()


def wrong_frame(value: Any, ids: list[str]) -> list[str]:
    """Everything in which the fields and the values of the examples break the format."""
    if not isinstance(value, dict) or set(value) != {"fields", "examples"}:
        return ["the reply needs one JSON object with exactly the keys fields and examples"]
    fields, examples = value["fields"], value["examples"]
    if not isinstance(fields, list) or not all(isinstance(f, dict) for f in fields) or not 4 <= len(fields) <= 9:
        return ["fields must be a list of 4 to 9 objects"]
    out = []
    names = [f.get("name") for f in fields]
    if not all(isinstance(n, str) and n for n in names) or len(set(map(str, names))) != len(names):
        out.append("every field needs a name of its own")
    for f in fields:
        if f.get("type") not in TYPES or not isinstance(f.get("about"), str):
            out.append(f"field {f.get('name')}: needs about, and a type of {', '.join(TYPES)}")
        if not isinstance(f.get("values") or [], list) or (f.get("values") and f.get("type") != "text"):
            out.append(f"field {f.get('name')}: values is a list and only for the type text")
    if out:
        return out
    if not isinstance(examples, dict) or set(examples) != set(ids):
        return [f"examples needs exactly {', '.join(ids)}"]
    return [f"{k}: {w}" for k, v in examples.items() if (w := wrong_fields(v, fields))]


def wrong_plan(value: Any, names: list[str], with_model: bool) -> list[str]:
    parts = value.get("parts") if isinstance(value, dict) else None
    if not isinstance(parts, list) or not 1 <= len(parts) <= MOST_PARTS or not all(isinstance(p, dict) for p in parts):
        return [f"the reply needs one JSON object with the key parts: a list of 1 to {MOST_PARTS} objects"]
    out = []
    for n, p in enumerate(parts, 1):
        if not isinstance(p.get("fields"), list) or not p["fields"] or not isinstance(p.get("how"), str):
            return [f"part {n} needs fields and how"]
        if with_model and p.get("by") not in ("code", "model"):
            out.append(f'part {n}: by must be "code" or "model"')
    given = [f for p in parts for f in p["fields"]]
    if sorted(map(str, given)) != sorted(names):
        out.append(f"every field must belong to exactly one part; the fields are {', '.join(names)}")
    return out


def json_block(text: str) -> Any:
    blocks = re.findall(r"^```json[ \t]*\n(.*?)^```", text, re.S | re.M)
    return last_object(blocks[-1]) if blocks else None


class Business:
    def __init__(self, out: Path, trade: str) -> None:
        self.out, self.trade, self.folder = out, trade, out / trade
        self.b = json.loads((OLD / trade / "business.json").read_text())
        self.gold = {k: v["right"] for k, v in json.loads((OLD / trade / "right.json").read_text()).items()}
        self.examples = [m for m in self.b["examples"] if self.gold[m["id"]]]
        self.messages = self.b["messages"]
        self.names: list[str] = []

    def load(self, name: str) -> Any:
        path = self.folder / name
        return json.loads(path.read_text()) if path.exists() else None

    def ask(self, name: str, prompt: str, effort: str = "high") -> tuple[str | None, str]:
        """The reply, and what happened. Only a call that failed technically is repeated, at most twice."""
        path = self.folder / "calls" / f"{name}.json"
        tries: list[Json] = json.loads(path.read_text())["tries"] if path.exists() else []
        limit = LIMIT[name.split("-")[0].removeprefix("r2")]
        while not tries or (tries[-1]["status"] == "failed" and len(tries) < 3):
            time.sleep((0, 30, 120)[len(tries)])
            waiting = {"status": "failed", "why": "broken off", "tokens": 0, "charged": limit, "input_tokens": 0}
            with LOCK:
                if spent(self.out) + limit > MOST_TOKENS:
                    print(self.trade, name, "not asked: the limit of tokens is reached", flush=True)
                    return None, "not asked"
                keep(path, {"prompt": prompt, "tries": [*tries, waiting]})
            done = call(prompt, limit, effort)
            if done["status"] == "failed":  # nobody knows for certain what it has used
                done["charged"] = limit
            tries.append(done)
            with LOCK:
                keep(path, {"prompt": prompt, "tries": tries})
            print(self.trade, name, done["status"], done["tokens"], "tokens", done.get("seconds"), "s", flush=True)
        last = tries[-1]
        return (last["reply"] if last["status"] == "replied" else None), last["status"]

    def until_good(self, name: str, first: str, check: Any, effort: str = "high") -> Json | None:
        """Steps 1 and 3: the format is asked for once more."""
        prompt = first
        for n in range(2):
            reply, status = self.ask(f"{name}-{n}", prompt, effort)
            value = last_object(reply or "")
            wrong = check(value) if reply else [f"it was {status}: longer than there was room for"]
            if not wrong:
                return value
            print(self.trade, name, n, "breaks the format", flush=True)
            prompt = say.repeat(first, wrong)
        return None

    # ------------------------------------------------------------ steps 1 and 2

    def decide(self, code: str, m: Json, fields: Json) -> Json:
        out = ncc_program.play(code, "decide", [fields, m["from"], m["received"], self.b["tables"]])
        why = out.get("error") or wrong_answer(out.get("answer"), self.b["commands"])
        return {"answer": None if why else out["answer"], "error": why, "seconds": out["seconds"]}

    def judged(self, code: str | None, frame: Json) -> tuple[str | None, bool, str]:
        """The program if it runs at all, whether all examples are right, and what happened."""
        why = ncc_program.refused(code, "decide") if code else "There is no complete program yet."
        if why:
            return None, False, str(why)
        ends = [self.decide(str(code), m, frame["examples"][m["id"]]) for m in self.examples]
        good = [same(e["answer"], self.gold[m["id"]]) for m, e in zip(self.examples, ends, strict=True)]
        lines = [
            f"- {m['id']}: {'right' if g else 'WRONG'}; answer: {say.dump(e['answer']) if e['answer'] else e['error']}"
            for m, e, g in zip(self.examples, ends, good, strict=True)
        ]
        return (None if all(e["error"] for e in ends) else code), all(good), "\n".join(lines)

    def frame(self) -> bool:
        if (self.folder / "frame.json").exists():
            return self.frame_there()
        ids = [m["id"] for m in self.examples]
        frame = self.until_good(
            "fields", say.fields(self.b, self.examples, self.gold, LIMIT["fields"]), lambda v: wrong_frame(v, ids)
        )
        code = None
        history = []
        if frame:
            reply, _ = self.ask("rules-0", say.rules(self.b, frame, LIMIT["rules"]))
            code, good, report = self.judged(code_of(reply or ""), frame)
            history.append({"runs": code is not None, "all_right": good, "report": report})
            if not good:
                first = say.frame_correction(self.b, self.examples, self.gold, frame, code, report, LIMIT["frame"])
                reply, _ = self.ask("frame-1", first)
                new = json_block(reply or "")
                changed = new if new and not wrong_frame(new, ids) else frame
                better, good, report = self.judged(code_of(reply or "") or code, changed)
                history.append({"runs": better is not None, "all_right": good, "report": report})
                if better:
                    frame, code = changed, better
        keep(self.folder / "frame.json", {"frame": frame, "code": code, "history": history})
        return self.frame_there()

    def frame_there(self) -> bool:
        found = self.load("frame.json")
        self.shape, self.code = found["frame"], found["code"]
        self.names = [f["name"] for f in self.shape["fields"]] if self.shape else []
        there = bool(self.shape and self.code)
        print(self.trade, "fields and rules program", "there" if there else "MISSING", flush=True)
        return there

    # ------------------------------------------------------------ steps 3 and 4

    def one_part(self, code: str, part: Json, m: Json, known: Json, ask: Ask | None) -> Json:
        """The values of one part for one message. An error, or a value that cannot be, is "not said"."""
        view = {k: m[k] for k in ("text", "from", "received")}
        out = ncc_program.play(
            code, "read", [view, self.b["tables"], known], ask if part.get("by") == "model" else None
        )
        said, error = out.get("answer"), out.get("error")
        if not error and not isinstance(said, dict):
            error = "the answer is no object"
        kinds = {f["name"]: f for f in self.shape["fields"]}
        values, invalid = {}, []
        for name in part["fields"]:
            value = said.get(name) if isinstance(said, dict) and not error else None
            if wrong_fields({name: value}, [kinds[name]]):
                invalid.append(name)
                value = None
            values[name] = value
        keys = {"values": values, "invalid": invalid, "error": error, "line": out.get("line")}
        return keys | {"asked": out["asked"], "seconds": out["seconds"]}

    def tried(self, code: str | None, parts: list[Json], n: int, ask: Ask) -> Json:
        """One part on the examples, with the right values of the earlier parts as `known`."""
        why = ncc_program.refused(code, "read") if code else "there was no complete part in it"
        if why:
            return {"runs": False, "wrong": None, "report": str(why)}
        before = [f for p in parts[:n] for f in p["fields"]]
        lines, wrong, errors = [], 0, 0
        for m in self.examples:
            truth = self.shape["examples"][m["id"]]
            end = self.one_part(str(code), parts[n], m, {k: truth[k] for k in before}, ask)
            errors += bool(end["error"])
            told = [f"### {m['id']}"] + ([f"error: {end['error']} (line {end['line']})"] if end["error"] else [])
            for name in parts[n]["fields"]:
                bad = end["values"][name] != truth[name] or type(end["values"][name]) is not type(truth[name])
                wrong += bad
                note = " (this value is not possible)" if name in end["invalid"] else ""
                told.append(
                    f"{name}: {say.dump(end['values'][name])}{note}, "
                    + (f"WRONG, it is {say.dump(truth[name])}" if bad else "right")
                )
            told += [f"asked the model: {a['prompt']}\nit said: {a['reply']}" for a in end["asked"]]
            lines.append("\n".join(told))
        return {"runs": errors < len(self.examples), "wrong": wrong, "report": "\n\n".join(lines)}

    def reading(self, arm: str, ask: Ask, effort: str, mark: str) -> bool:
        path = self.folder / f"{arm}.json"
        if not path.exists():
            keep(path, self.make_reading(arm, ask, effort, mark))
        found = self.load(path.name)
        there = bool(found["parts"]) and all(p["code"] for p in found["parts"])
        print(self.trade, arm, "complete" if there else "INCOMPLETE", flush=True)
        return there

    def make_reading(self, arm: str, ask: Ask, effort: str, mark: str) -> Json:
        with_model = ARMS[arm]
        limit = LIMIT["part"]
        planned = self.until_good(
            f"{mark}plan-{arm}",
            say.plan(self.b, self.examples, self.shape, with_model, LIMIT["plan"]),
            lambda v: wrong_plan(v, self.names, with_model),
            effort,
        )
        if not planned:
            return {"effort": effort, "parts": []}
        parts = [
            {"fields": p["fields"], "by": p["by"] if with_model else "code", "how": p["how"]} for p in planned["parts"]
        ]
        prompts = [say.part(self.b, self.examples, self.shape, parts, n, limit) for n in range(len(parts))]

        def write(n: int, prompt: str, turn: int) -> Json:
            reply, status = self.ask(f"{mark}part-{arm}-{n + 1}-{turn}", prompt, effort)
            code = code_of(reply) if reply else None
            end = self.tried(code, parts, n, ask)
            if reply is None:
                end["report"] = "it was longer than there was room for." if status == "cut" else f"it was {status}."
            return end | {"code": code}

        with ThreadPoolExecutor(MOST_PARTS) as pool:
            ends = list(pool.map(lambda n: write(n, prompts[n], 0), range(len(parts))))
            order = sorted(
                (n for n, e in enumerate(ends) if not e["runs"] or e["wrong"]),
                key=lambda n: (ends[n]["runs"], -(ends[n]["wrong"] or 0), n),
            )[:MOST_CORRECTIONS]
            again = {n: say.part_correction(prompts[n], ends[n]["code"], ends[n]["report"]) for n in order}
            newer = dict(zip(order, pool.map(lambda n: write(n, again[n], 1), order), strict=True))
        rows = []
        for n, p in enumerate(parts):
            versions = [ends[n], *([newer[n]] if n in newer else [])]
            good = [v for v in versions if v["runs"]]
            rows.append(p | {"code": good[-1]["code"] if good else None, "versions": versions})
        return {"effort": effort, "parts": rows}

    def both_readings(self, ask: Ask, effort: str, mark: str = "") -> bool:
        with ThreadPoolExecutor(2) as pool:
            return all(list(pool.map(lambda arm: self.reading(arm, ask, effort, mark), ARMS)))

    # ------------------------------------------------------------ the arms

    def ready(self) -> bool:
        return self.load("frame.json") is not None and self.frame_there()

    def play_reading(self, arm: str, ask: Ask, pool: ThreadPoolExecutor) -> None:
        found = self.load(f"{arm}.json")
        if not found or not found["parts"] or not all(p["code"] for p in found["parts"]):
            print(self.trade, arm, "has no complete program: not played", flush=True)
            return

        def one(m: Json) -> Json:
            known: Json = {}
            ends = []
            for p in found["parts"]:
                ends.append(self.one_part(p["code"], p, m, dict(known), ask))
                known |= ends[-1]["values"]
            last = self.decide(self.code, m, known)
            wrong = [e["error"] for e in [*ends, last] if e["error"]]
            return {"answer": last["answer"], "errors": wrong, "fields": known, "parts": ends}

        ends = pool.map(one, self.messages)
        keep(self.folder / f"answers-{arm}.json", {m["id"]: e for m, e in zip(self.messages, ends, strict=True)})
        print(self.trade, arm, "played", flush=True)

    def play_reference(self, ask: Ask, pool: ThreadPoolExecutor) -> None:
        code = (OLD / self.trade / "programmera.py").read_text()

        def one(m: Json) -> Json:
            reply = ask(old.small_reader(self.b, m))
            fields = self.possible(last_object(reply) or {}, self.b["fields"])
            end = self.decide(code, m, fields)
            return {"answer": end["answer"], "errors": [end["error"]] if end["error"] else [], "fields": fields} | {
                "reply": reply
            }

        ends = pool.map(one, self.messages)
        keep(self.folder / "answers-reference.json", {m["id"]: e for m, e in zip(self.messages, ends, strict=True)})
        print(self.trade, "reference played", flush=True)

    def strong(self) -> None:
        if not self.ready():
            return
        prompt = say.strong_reader(self.b, self.examples, self.shape, self.messages, LIMIT["strong"])
        reply, status = self.ask("strong-0", prompt)
        if status == "not asked":
            return  # not measured
        said = last_object(reply or "") or {}
        rows = {}
        for m in self.messages:
            values = said.get(m["id"])
            if not isinstance(values, dict):  # a message that was not read is no message in which nothing was said
                rows[m["id"]] = {"answer": None, "errors": [f"not read ({status})"], "fields": None}
                continue
            fields = self.possible(values, self.shape["fields"])
            end = self.decide(self.code, m, fields)
            rows[m["id"]] = {"answer": end["answer"], "errors": [end["error"]] if end["error"] else []}
            rows[m["id"]] |= {"fields": fields}
        keep(self.folder / "answers-strong-reader.json", rows)

    def possible(self, values: Json, fields: list[Json]) -> Json:
        """A value that a field cannot have is "not said"."""
        found = {f["name"]: values.get(f["name"]) for f in fields}
        return {
            f["name"]: None if wrong_fields({f["name"]: found[f["name"]]}, [f]) else found[f["name"]] for f in fields
        }

    def direct(self) -> None:
        groups = [self.messages[n : n + TEN] for n in range(0, len(self.messages), TEN)]

        def one(group: list[Json]) -> Json | None:
            prompt = f"{old.direct(self.b, self.gold, group)} {say.room(LIMIT['direct'])}"
            reply, status = self.ask(f"direct-{group[0]['id']}", prompt)
            return None if status == "not asked" else last_object(reply or "") or {}

        with ThreadPoolExecutor(len(groups)) as pool:
            ends = list(pool.map(one, groups))
        rows = {}
        for group, answers in zip(groups, ends, strict=True):
            for m in group if answers is not None else []:
                why = wrong_answer(answers.get(m["id"]), self.b["commands"])
                rows[m["id"]] = {"answer": None if why else answers[m["id"]], "errors": [why] if why else []}
        keep(self.folder / "answers-direct.json", rows)

    def free(self, ask: Any) -> None:
        some = self.messages[::4]  # all languages
        head = old.free(self.b, self.gold)
        with ThreadPoolExecutor(len(some)) as pool:
            replies = list(pool.map(lambda m: ask(old.message(m), head), some))
        rows = {}
        for m, reply in zip(some, replies, strict=True):
            why = wrong_answer(last_object(reply), self.b["commands"])
            rows[m["id"]] = {"answer": None if why else last_object(reply), "errors": [why] if why else []}
            rows[m["id"]] |= {"reply": reply}
        keep(self.folder / "answers-free.json", rows)


def practice(b: Business, ask: Ask) -> Json:
    """Section 3 of the registration: at most two rounds, and what follows."""
    if not b.frame():
        return {"complete": False, "effort": None, "rounds": 1, "ended": "step 1 or 2 gave nothing"}
    if b.both_readings(ask, "high"):
        return {"complete": True, "effort": "high", "rounds": 1}
    first = b.folder / "round1"
    first.mkdir(exist_ok=True)
    for arm in ARMS:  # kept, not used
        if (b.folder / f"{arm}.json").exists() and not (first / f"{arm}.json").exists():
            (b.folder / f"{arm}.json").rename(first / f"{arm}.json")
    good = b.both_readings(ask, "medium", "r2")
    return {"complete": good, "effort": "medium" if good else None, "rounds": 2}


def main() -> None:
    ncc_program.CALLS = 1  # every part runs on its own and may ask once: at most 4 questions for a message
    step, folder = sys.argv[1], Path(sys.argv[2])
    all_of = [Business(folder, trade) for trade in old.TRADES]
    setting = folder / "practice.json"
    if step == "ask":
        with ThreadPoolExecutor(8) as pool:
            for end in [pool.submit(f) for b in all_of for f in (b.strong, b.direct)]:
                end.result()
        print(spent(folder), "tokens in all", flush=True)
        return
    from ncc_local import Local

    local = Local("large", 500) if step == "free" else Local("small", 300)
    if step == "practice":
        if not setting.exists():
            keep(setting, practice(next(b for b in all_of if b.trade == PRACTICE), local.ask))
        print(setting.read_text(), flush=True)
    elif step == "compile":
        found = json.loads(setting.read_text())
        if not found["complete"]:
            raise SystemExit("practice has failed: the run ends")

        def whole(b: Business) -> None:
            if b.frame():
                b.both_readings(local.ask, found["effort"])

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(whole, [b for b in all_of if b.trade != PRACTICE]))
    elif step == "play":
        with ThreadPoolExecutor(8) as pool:
            for b in all_of:
                if b.ready():
                    for arm in ARMS:
                        b.play_reading(arm, local.ask, pool)
                b.play_reference(local.ask, pool)
    elif step == "free":
        for b in all_of:
            b.free(local.ask)
    old_log = folder / f"local-{step}.json"
    keep(old_log, (json.loads(old_log.read_text()) if old_log.exists() else []) + local.log)
    print(spent(folder), "tokens in all", flush=True)


if __name__ == "__main__":
    main()

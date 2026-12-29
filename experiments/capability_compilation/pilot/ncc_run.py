"""The steps of the pilot (`PILOT_REGISTRATION.md`). What is already there is not asked for again.

    python ncc_run.py write OUT      authors, programmers, readers; then the messages that count
    python ncc_run.py first OUT      one compiled program; if its reply is cut, the pilot ends here
    python ncc_run.py compile OUT    both compiled programs, with one correction each, and `direct`
    python ncc_run.py play OUT       compiled, compiled-without-model, reference, on all messages
    python ncc_run.py free OUT       the 4B on ten messages of each business

Every reply is kept in OUT/BUSINESS/calls, failed ones too. As root, because programs get a user of their own.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "weight_space/studies/wsp2")]
import ncc_prompts as say  # noqa: E402
import wsp2_run  # noqa: E402
from ncc_business import code_of, faults, last_object, same, wrong_answer, wrong_fields  # noqa: E402
from ncc_program import play, refused  # noqa: E402

Json = dict[str, Any]
wsp2_run.SYSTEM = say.SYSTEM
MOST_TOKENS = 1_500_000  # of the second attempt (PILOT_SECOND.md)
LIMIT = {"author": 64_000, "reader": 40_000, "compiled": 64_000, "direct": 29_000}
OTHER = 32_000
TRIES, CORRECTIONS, TEN = 3, 1, 10
ARMS = {"compiled": True, "compiled-without-model": False}


FIRST = ("tools", "compiled")


class Budget:
    """A call may start only if its whole limit still fits beside what is used and what is running."""

    def __init__(self) -> None:
        self.lock, self.running = threading.Lock(), 0

    def start(self, out: Path, limit: int) -> None:
        with self.lock:
            if spent(out) + self.running + limit > MOST_TOKENS:
                raise SystemExit("the limit of tokens is reached")
            self.running += limit

    def end(self, limit: int) -> None:
        with self.lock:
            self.running -= limit


BUDGET = Budget()


class Business:
    def __init__(self, out: Path, trade: str) -> None:
        self.out, self.trade, self.folder = out, trade, out / trade
        (self.folder / "calls").mkdir(parents=True, exist_ok=True)

    def ask(self, name: str, prompt: str) -> str | None:
        """One new conversation. A call that fails technically is repeated at most twice; a cut reply is not."""
        path = self.folder / "calls" / f"{name}.json"
        if not path.exists():
            tries: list[Json] = []
            limit = LIMIT.get(name.partition("-")[0], OTHER)
            for wait in (0, 30, 120):
                time.sleep(wait)
                BUDGET.start(self.out, limit)
                try:
                    tries.append(wsp2_run.call(prompt, limit))
                    if tries[-1]["status"] == "failed":  # nobody knows for certain what it has used
                        tries[-1]["charged"] = limit
                    self.keep(f"calls/{name}.json", {"prompt": prompt, "tries": tries})
                finally:
                    BUDGET.end(limit)
                if tries[-1]["status"] != "failed":
                    break
            print(self.trade, name, tries[-1]["status"], sum(t["tokens"] for t in tries), "tokens", flush=True)
        last = json.loads(path.read_text())["tries"][-1]
        return last["reply"] if last["status"] == "replied" else None

    def keep(self, name: str, value: Any) -> None:
        path = self.folder / name
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
        part.rename(path)

    def load(self, name: str) -> Any:
        return json.loads((self.folder / name).read_text())

    def until_good(self, name: str, first: str, check: Any, what: str) -> Any:
        """The value of the first reply without a fault, told its faults at most twice."""
        prompt = first
        for n in range(TRIES):
            reply = self.ask(f"{name}-{n}", prompt)
            value, wrong = check(reply or "")
            if not wrong:
                return value
            print(self.trade, name, n, wrong[:4], flush=True)
            prompt = say.repair(first, reply or "(it was cut because it was too long)", wrong, what)
        raise RuntimeError(f"{self.trade}: no good {name} in {TRIES} tries")

    def decided(self, code: str, m: Json, fields: Json) -> Json:
        b = self.business
        out = play(code, "decide", [fields, m["from"], m["received"], copy.deepcopy(b["tables"])])
        why = out.get("error") or wrong_answer(out.get("answer"), b["commands"])
        return {"error": why, "line": out.get("line")} if why else out["answer"]

    def write(self) -> None:
        def business(reply: str) -> tuple[Any, list[str]]:
            value = last_object(reply)
            return value, faults(value)

        b = self.business = self.until_good("author", say.author(self.trade), business, "JSON object")
        self.keep("business.json", b)

        def program(reply: str) -> tuple[Any, list[str]]:
            code = code_of(reply)
            why = refused(code, "decide") if code else "there is no ```python block"
            if why:
                return None, [why]
            ends = [self.decided(str(code), m, m["fields"]) for m in say.both(b)]
            # Only what went wrong and where, never what was in the fields.
            return code, sorted({f"line {e['line']}: {e['error']}" for e in ends if "error" in e})

        def values(reply: str) -> tuple[Any, list[str]]:
            value = last_object(reply)
            if not isinstance(value, dict) or set(value) != {m["id"] for m in say.both(b)}:
                return None, ["the object needs every message id and nothing else"]
            wrong = [f"{k}: {w}" for k, v in value.items() if (w := wrong_fields(v, b["fields"]))]
            return value, wrong

        with ThreadPoolExecutor(3) as pool:
            ask = [pool.submit(self.until_good, f"programmer{n}", say.programmer(b), program, "program") for n in "ab"]
            read = pool.submit(self.until_good, "reader", say.reader(b), values, "JSON object")
            first, second = (a.result() for a in ask)
            seen = read.result()
        for n, code in zip("ab", (first, second), strict=True):
            (self.folder / f"programmer{n}.py").write_text(code)
        self.keep("reader.json", seen)
        rows = {}
        for m in say.both(b):
            three = (first, m["fields"]), (second, m["fields"]), (first, seen[m["id"]])
            one, two, third = (self.decided(c, m, f) for c, f in three)
            agreed = "error" not in one and same(one, two) and same(one, third)
            rows[m["id"]] = {"first": one, "second": two, "reader": third, "right": one if agreed else None}
        self.keep("right.json", rows)

    def ready(self) -> None:
        self.business = self.load("business.json")
        self.right: Json = {k: v["right"] for k, v in self.load("right.json").items()}

    def tried(self, code: str, m: Json, ask: Any) -> Json:
        view = {k: m[k] for k in ("text", "from", "received")}
        out = play(code, "answer", [view, copy.deepcopy(self.business["tables"])], ask)
        why = out.get("error") or wrong_answer(out.get("answer"), self.business["commands"])
        return out | {"error": why, "answer": None} if why else out

    def all_tried(self, code: str, messages: list[Json], ask: Any) -> list[Json]:
        with ThreadPoolExecutor(8) as pool:
            return list(pool.map(lambda m: self.tried(code, m, ask), messages))

    def compile(self, arm: str, ask: Any) -> None:
        b, with_model = self.business, ARMS[arm]
        path = self.folder / f"{arm}.py"
        first = prompt = say.compiler(b, self.right, with_model)
        code: str | None = None
        examples = [m for m in b["examples"] if self.right[m["id"]]]
        for n in range(1 + CORRECTIONS):
            reply = self.ask(f"{arm}-{n}", prompt)
            if reply is None:  # cut: asked again it would most likely end in the same way
                break
            new = code_of(reply)
            why = refused(new, "answer") if new else "there was no complete program in your reply"
            code = new or code
            if why:
                report = why
            else:
                ends = self.all_tried(str(new), examples, ask if with_model else None)
                parts = []
                for m, end in zip(examples, ends, strict=True):
                    got = say.dump(end["answer"]) if end.get("answer") else f"error: {end['error']}"
                    talk = "".join(f"\nasked the model: {a['prompt']}\nit said: {a['reply']}" for a in end["asked"])
                    good = "right" if same(end.get("answer"), self.right[m["id"]]) else "WRONG"
                    parts.append(f"### {m['id']}: {good}\nanswer: {got}{talk}")
                report = "\n\n".join(parts)
            prompt = say.correction(first, code, report)
        path.write_text(code or "")

    def direct(self) -> None:
        groups = [self.business["messages"][n : n + TEN] for n in range(0, 40, TEN)]

        def one(group: list[Json]) -> Json:
            reply = self.ask(f"direct-{group[0]['id']}", say.direct(self.business, self.right, group))
            return last_object(reply or "") or {}

        with ThreadPoolExecutor(len(groups)) as pool:
            answers = {k: v for found in pool.map(one, groups) for k, v in found.items()}
        commands = self.business["commands"]
        rows = {}
        for m in self.business["messages"]:
            answer = answers.get(m["id"])
            why = wrong_answer(answer, commands)
            rows[m["id"]] = {"answer": None if why else answer, "error": why}
        self.keep("direct.json", rows)

    def play(self, ask: Any) -> None:
        messages = self.business["messages"]
        with ThreadPoolExecutor(8) as pool:
            for arm, with_model in ARMS.items():
                code = (self.folder / f"{arm}.py").read_text()
                why = refused(code, "answer")
                if why:
                    ends = [{"error": why, "answer": None, "asked": [], "seconds": 0.0} for _ in messages]
                else:
                    ends = list(
                        pool.map(lambda m, c=code, w=with_model: self.tried(c, m, ask if w else None), messages)
                    )
                self.keep(f"{arm}.json", {m["id"]: e for m, e in zip(messages, ends, strict=True)})
                print(self.trade, arm, "played", flush=True)
        code = (self.folder / "programmera.py").read_text()

        def by_reference(m: Json) -> Json:
            reply = ask(say.small_reader(self.business, m))
            said = last_object(reply) or {}
            fields = {f["name"]: said.get(f["name"]) for f in self.business["fields"]}
            for f in self.business["fields"]:  # a value that cannot be is as if nothing was said
                if wrong_fields({f["name"]: fields[f["name"]]}, [f]):
                    fields[f["name"]] = None
            end = self.decided(code, m, fields)
            wrong = end.get("error")
            return {"answer": None if wrong else end, "error": wrong, "fields": fields, "reply": reply}

        with ThreadPoolExecutor(8) as pool:
            ends = list(pool.map(by_reference, messages))
        self.keep("reference.json", {m["id"]: e for m, e in zip(messages, ends, strict=True)})
        print(self.trade, "reference played", flush=True)

    def free(self, ask: Any) -> None:
        some = [m for n, m in enumerate(self.business["messages"]) if n % 4 == 0]  # all languages
        head = say.free(self.business, self.right)
        with ThreadPoolExecutor(len(some)) as pool:
            replies = list(pool.map(lambda m: ask(say.message(m), head), some))
        rows = {}
        for m, reply in zip(some, replies, strict=True):
            answer = last_object(reply)
            why = wrong_answer(answer, self.business["commands"])
            rows[m["id"]] = {"answer": None if why else answer, "error": why, "reply": reply}
        self.keep("free.json", rows)


def spent(out: Path) -> int:
    calls = [json.loads(p.read_text()) for p in out.glob("*/calls/*.json")]
    return sum(max(t["tokens"], t.get("charged", 0)) for c in calls for t in c["tries"])


def main() -> None:
    step, folder = sys.argv[1], Path(sys.argv[2])
    all_of = [Business(folder, trade) for trade in say.TRADES]
    if step == "write":
        with ThreadPoolExecutor(4) as pool:
            for end in [pool.submit(b.write) for b in all_of]:
                end.result()
        return
    for b in all_of:
        b.ready()
    if step == "first":
        trade, arm = FIRST
        b = next(b for b in all_of if b.trade == trade)
        reply = b.ask(f"{arm}-0", say.compiler(b.business, b.right, ARMS[arm]))
        print("go on" if reply and code_of(reply) else "stop: no program", flush=True)
        return
    from ncc_local import Local

    local = Local("large", 500) if step == "free" else Local("small", 300)
    if step == "compile":
        with ThreadPoolExecutor(4) as pool:
            work = [pool.submit(b.compile, arm, local.ask) for b in all_of for arm in ARMS]
            for end in [*work, *(pool.submit(b.direct) for b in all_of)]:
                end.result()
    elif step == "play":
        for b in all_of:
            b.play(local.ask)
    elif step == "free":
        for b in all_of:
            b.free(local.ask)
            print(b.trade, "free played", flush=True)
    (folder / f"local-{step}.json").write_text(json.dumps(local.log, indent=0) + "\n")


if __name__ == "__main__":
    main()

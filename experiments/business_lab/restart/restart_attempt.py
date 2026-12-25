"""One attempt of a worker at one ticket, and the notebook that lets the next attempt go on (`B6B_REGISTRATION.md`).

A worker is a generator that yields prompts and acts at a desk, as in B5. This file puts itself between the worker, the
model and the engine: ask the model, store its answer, act, store the results, ask again. A new attempt gets the stored
steps back without the model and without the engine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / "employees"), str(LAB / "customers")]
import employee_customer  # noqa: E402
import employee_tools  # noqa: E402
from employee_study import digest  # noqa: E402
from employee_workflow import Prompt, Steps  # noqa: E402

Json = dict[str, Any]
#: Where an attempt can be stopped, in the order in which a step passes them.
PLACES = ("answer-stored", "command-given", "results-stored")
EFFECTS = ("returns.open", "exchanges.open", "orders.reorder")
ARMS = ("calm", "forget", "notebook")


class Replaced(Exception):
    """Another attempt holds the ticket now."""


class Halted(Exception):
    """The accident: this attempt ends here and does nothing more."""


class Link:
    """`bizlab desk`, in its own process."""

    def __init__(self, bizlab: str, run: str, goals: str, control: str | None = None) -> None:
        command = [bizlab, "desk", run, goals, *([control] if control else [])]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, request: Json) -> Json:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the desk stopped")
        answer: Json = json.loads(line)
        return answer

    def close(self) -> None:
        assert self.process.stdin
        self.process.stdin.close()
        self.process.wait(timeout=30)


class Desk(employee_tools.Desk):
    """The desk of B5. Only the way to the engine is another one, so what the worker reads is the same."""

    def __init__(self, attempt: Attempt, card: Json) -> None:
        self.attempt, self.card, self.episode = attempt, card, card["episode"]
        self.company, self.example = employee_tools.COMPANY, "old"
        self.calls: list[Json] = []
        self.chat: list[Json] = [{"from": "customer", "text": employee_customer.first_message(card)}]
        self.ended = False

    def call(self, tool: Any, args: Any) -> Json:
        key = str(len(self.calls) + 1)
        reply = self.attempt.act(key, {"tool": tool, "args": args})
        if "error" in reply:
            status, result = "invalid", {"ok": False, "error": reply["error"]}
        elif not reply["ok"]:
            code = reply["code"]
            meaning = employee_tools.CODES.get(code, "Not possible.")
            status, result = "refused", {"ok": False, "code": code, "meaning": meaning}
        else:
            status, result = "ok", {"ok": True, **employee_tools._readable(tool, reply["data"])}
        if "granted" in reply:
            result["granted"] = reply["granted"]
        self.calls.append({"name": tool, "args": args, "result": result, "status": status, "key": key})
        if status == "ok":
            if tool in ("ticket.close", "ticket.escalate"):
                self.ended = True
            if tool in ("customer.ask", "customer.reply"):
                self.chat.append({"from": "employee", "text": args["text"]})
            if tool == "customer.ask":
                self.chat.append({"from": "customer", "text": reply["heard"]})
        return result


class Attempt:
    """Takes the ticket when it is made. Then `begin`, and `give` for every prompt that comes back.

    `log` gets every command and every answer as it happens, for the count afterwards. `stop` is asked at every place
    where the attempt could end; it raises `Halted`, or waits, or does nothing.
    """

    def __init__(
        self,
        link: Link,
        url: str,
        card: Json,
        arm: str,
        worker: Callable[[Attempt], Steps],
        log: Callable[[Json], None],
        stop: Callable[[Attempt, str], None] = lambda attempt, place: None,
        late_answers: bool = False,
        label: str | None = None,
    ) -> None:
        self.link, self.url, self.arm, self.log, self.stop = link, url, arm, log, stop
        self.late_answers = late_answers  # planted fault K3
        self.episode: str = card["episode"]
        self.desk = Desk(self, card)
        self.step = 0
        self.done: list[Json] = []  # what the tools returned in this step
        self.answer: Json | None = None  # with K3: not stored yet
        self.replayed = 0  # answers taken from the notebook
        opened = link.ask({"op": "open", "url": url, "episode": self.episode, "text": self.desk.chat[0]["text"]})
        self.over: str | None = "already-ended" if opened["ended"] else None
        self.lease: int = opened.get("lease", 0)
        self.stored = {(e["step"], e["part"]): e for e in opened.get("entries", [])} if arm == "notebook" else {}
        self.label = label or str(self.lease)  # with the episode and the step it names an answer and its random numbers
        self.note({"opened": opened["ended"]})
        self.worker = worker(self)

    def note(self, what: Json) -> None:
        self.log({"episode": self.episode, "lease": self.lease, "step": self.step} | what)

    def begin(self) -> Prompt | None:
        """The first prompt that has no stored answer. `None` when the attempt is over."""
        return None if self.over else self._go(None)

    def give(self, answer: Json) -> Prompt | None:
        """The model's answer to the last prompt: store it, act on it, and return the next prompt."""
        self.note({"answer": answer["text"], "stored": False})
        try:
            self._write("answer", answer, self.sha)
        except Replaced:
            return self._replaced("answer")
        return self._go(answer["text"])

    def _replaced(self, at: str) -> None:
        self.over = "replaced"
        self.note({"replaced": at})

    def _write(self, part: str, body: Any, sha: str | None = None) -> None:
        if self.arm != "notebook":
            return
        if self.late_answers and part == "answer":
            self.answer = {"body": body, "sha": sha}
            return
        entry = {"episode": self.episode, "step": self.step, "part": part, "prompt_sha256": sha, "body": body}
        said = self.link.ask({"op": "note", "url": self.url, "lease": self.lease, "entry": entry})
        if not said["written"]:
            raise Replaced

    def act(self, key: str, command: Json) -> Json:
        """One command. In a step whose results are stored, the stored reply."""
        known = self.stored.get((self.step, "results"))
        if known:
            place = len(self.done)
            row: Json = known["body"][place] if place < len(known["body"]) else {}
            if row.get("key") != key or row.get("command") != command:
                raise RuntimeError(f"{self.episode} step {self.step}: another command than the stored one")
            self.done.append(row)
            self.note({"key": key, "command": command, "reply": row["reply"], "stored": True})
            return row["reply"]
        if not self.done and self.step:
            self.stop(self, "answer-stored")
        card = self.desk.card
        answers = [employee_customer.answer(card, n) for n in (0, 1)]
        reply = self.link.ask(
            {"op": "tool", "url": self.url, "episode": self.episode, "lease": self.lease}
            | {"key": f"{self.episode}/{key}", "command": command, "answers": answers}
        )
        self.note({"key": key, "command": command, "reply": reply, "stored": False})
        if reply.get("code") == "stale-lease":
            raise Replaced
        self.done.append({"key": key, "command": command, "reply": reply})
        self.stop(self, "command-given")
        return reply

    def _go(self, text: str | None) -> Prompt | None:
        while True:
            try:
                prompt = self.worker.send(text)  # type: ignore[arg-type]
            except StopIteration:
                prompt = None
            except Replaced:
                self._replaced("command")
                return None
            if (self.step, "results") not in self.stored:
                try:
                    if self.answer:
                        kept, self.answer = self.answer, None
                        self.late_answers = False
                        self._write("answer", kept["body"], kept["sha"])
                        self.late_answers = True
                    self._write("results", self.done)
                except Replaced:
                    self._replaced("results")
                    return None
                self.stop(self, "results-stored")
            elif len(self.done) != len(self.stored[self.step, "results"]["body"]):
                raise RuntimeError(f"{self.episode} step {self.step}: fewer commands than stored")
            if prompt is None:
                self.over = "ended" if self.desk.ended else "given-up"
                self.note({"over": self.over})
                return None
            self.step, self.done = self.step + 1, []
            self.sha = digest(prompt)
            known = self.stored.get((self.step, "answer"))
            if known is None:
                prompt.name = f"{self.episode}/{self.label}/{self.step}"
                return prompt
            if known["prompt_sha256"] != self.sha:
                raise RuntimeError(f"{self.episode} step {self.step}: the stored answer belongs to another prompt")
            self.replayed += 1
            text = known["body"]["text"]
            self.note({"answer": text, "stored": True})

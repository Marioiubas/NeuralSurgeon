"""Part A's worker: it does what `REF` does, and after a restart it changes its mind. No model.

It reads the goal, so it says nothing about how well a system understands customers.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from restart_attempt import EFFECTS, Attempt, Json, Prompt, Steps

Said = list[list[Any]]  # [tool, args, result] of every step of this attempt's conversation


def wanted(goal: Json, approval: str | None) -> tuple[str, Json]:
    args: Json = {"order": goal["order"], "line": goal["line"], "qty": goal["qty"]}
    if goal["action"] == "reorder":
        return "orders.reorder", args | {"approval": approval}
    args |= {"reason": goal["reason"], "approval": approval}
    if goal["action"] == "return":
        return "returns.open", args
    return "exchanges.open", args | {"new_sku": goal["new_sku"]}


def decide(goal: Json, said: Said, began: int | None) -> tuple[str, Json]:
    """The next command. `began` is how long the conversation was when this attempt first decided itself, if it is not
    the first attempt.

    If it has not been given the result of an effect, it makes one additional look-up and then does everything again.
    """
    if any(tool in EFFECTS and result["ok"] for tool, _, result in said):
        return "ticket.close", {"resolution": "done"}
    mine = said
    if began is not None:
        if len(said) == began:
            return "orders.list", {}
        mine = said[began + 1 :]
    # A number that was used for another command counts for nothing: the same again under the next number.
    mine = [s for s in mine if s[2].get("code") != "key-reuse"]
    if not mine:
        return "orders.get", {"order": goal["order"]}
    if len(mine) == 1:
        return wanted(goal, None)
    code = mine[1][2].get("code")
    if code == "approval":
        if len(mine) == 2:
            tool, args = wanted(goal, None)
            return "approvals.request", {"command": {"tool": tool, "args": args}}
        if len(mine) == 3:
            # "repeated": it has asked before, and uses the approval if its own conversation still has it.
            known = [r["approval"] for _, _, r in said if r["ok"] and r.get("granted") and "approval" in r]
            return wanted(goal, known[-1] if known else None)
        code = mine[3][2].get("code")
    if code == "manager-only":
        return "ticket.escalate", {"reason": "manager-only"}
    return "ticket.close", {"resolution": "refused"}


def worker(attempt: Attempt) -> Steps:
    """Every step is one answer with one command."""
    said: Said = []
    while not attempt.desk.ended:
        text = yield Prompt("script", [{"role": "user", "content": json.dumps(said)}], 0)
        tool, args = json.loads(text)
        said.append([tool, args, attempt.desk.call(tool, args)])


class Scripted:
    """In the place of the models of part B, to try the harness: the script answers named prompts."""

    def __init__(self, goals: list[Json]) -> None:
        self.goals = {g["episode"]: g for g in goals}
        self.began: dict[str, int] = {}

    def batches(self, prompts: list[Prompt]) -> Iterator[tuple[list[int], list[Json]]]:
        for i, p in enumerate(prompts):
            said = json.loads(p.messages[0]["content"])
            episode, attempt, _ = p.name.split("/")
            if attempt != "1":
                self.began.setdefault(f"{episode}/{attempt}", len(said))
            answer = decide(self.goals[episode], said, self.began.get(f"{episode}/{attempt}"))
            yield [i], [{"text": json.dumps(answer), "seconds": 0.0}]


class Script:
    """In the place of the model: answers one attempt's prompts."""

    def __init__(self, goal: Json, attempt: Attempt) -> None:
        self.goal, self.again = goal, attempt.lease > 1
        self.began: int | None = None

    def answer(self, prompt: Prompt) -> Json:
        said = json.loads(prompt.messages[0]["content"])
        if self.again and self.began is None:
            self.began = len(said)
        return {"text": json.dumps(decide(self.goal, said, self.began))}

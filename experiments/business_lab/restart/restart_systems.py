"""The two systems of `B6B_REGISTRATION.md` at the desk of an attempt. Unchanged from B5."""

from __future__ import annotations

import employee_agent
import employee_workflow
import restart_script
from restart_attempt import EFFECTS, Attempt, Halted, Json, Steps

SYSTEMS = ("flow", "free")
TRY = "script"  # the script of part A at the desk of part B, only to try the harness


def flow(attempt: Attempt) -> Steps:
    return employee_workflow.run(attempt.desk, employee_workflow.model_reader, {}, guard=True)


def free(attempt: Attempt) -> Steps:
    return employee_agent.run(attempt.desk, None, {}, employee_agent.parse_functions)


WORKERS = {"flow": flow, "free": free, TRY: restart_script.worker}


def is_effect(row: Json) -> bool:
    """A command with its reply that carried out a return, an exchange or a reorder."""
    return row["command"]["tool"] in EFFECTS and row["reply"].get("ok") is True


def after_first_effect(attempt: Attempt, place: str) -> None:
    """The accident of part B: the attempt ends before the result is stored or seen."""
    if place == "command-given" and is_effect(attempt.done[-1]):
        attempt.note({"halted": place})
        raise Halted

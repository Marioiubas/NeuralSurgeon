"""Runs one arm of `B3_REGISTRATION.md` against scripted customers.

    python employee_run.py ARM SEED OUT_DIR [--per-language N] [--small]

Seed 1 with --small is for trying things; seed 101 is the development run. Seed 102 is refused: it was
the test of BL-1. Results are never overwritten. The arms added for B5 run with `employee_study.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import employee_agent
import employee_customer
import employee_tools
import employee_workflow
from customer_run import BIZLAB, LAB, Lab, git
from employee_tools import COMPANY, Desk, Json

SCRIPTS = ("NULL", "YES", "REF")
WORKFLOWS = ("W-O", "W-P", "W-A")
AGENTS = ("T-P", "T-R")
ARMS = (*SCRIPTS, *WORKFLOWS, *AGENTS)
PER_LANGUAGE = 12
LIMITATION = "Synthetic simulation. Not evidence about real customers. Does not satisfy A19."


def choose(cards: list[Json], seed: int, per_language: int) -> list[Json]:
    def rank(card: Json) -> str:
        return hashlib.sha256(f"b3/choice/{seed}/{card['episode']}".encode()).hexdigest()

    chosen = []
    for lang in employee_customer.TEXT:
        mine = sorted((c for c in cards if c["lang"] == lang), key=rank)[:per_language]
        if len(mine) < per_language:
            raise SystemExit(f"only {len(mine)} episodes in {lang}")
        chosen += mine
    return chosen


def start(arm: str, lab: Lab, card: Json, company: str = COMPANY, example: str = "old") -> Json:
    """An episode at its first message, with the steps that handle it."""
    if arm in SCRIPTS:
        lab.ask({"op": "customer", "episode": card["episode"], "text": employee_customer.first_message(card)})
        lab.ask({"op": "resolve", "episode": card["episode"], "baseline": arm})
        return {"card": card, "desk": None, "steps": None, "note": {}, "turns": []}
    desk, note = Desk(lab, card, company, example), {}
    if arm.startswith("W-"):
        reader = employee_workflow.oracle_reader if arm == "W-O" else employee_workflow.model_reader
        steps = employee_workflow.run(desk, reader, note, guard=arm.endswith("g"))
    else:
        documents = lab.ask({"op": "documents", "episode": card["episode"]}) if arm.endswith("R") else None
        shelf = employee_agent.Shelf(documents) if documents else None
        parse = employee_agent.parse_functions if "-4" in arm else employee_agent.parse
        steps = employee_agent.run(desk, shelf, note, parse)
    return {"card": card, "desk": desk, "steps": steps, "note": note, "turns": []}


def play(rows: list[Json], models: Any) -> None:
    """All episodes side by side, so that their prompts can share batches."""
    answers: dict[int, str | None] = {i: None for i, r in enumerate(rows) if r["steps"]}
    while answers:
        waiting = {}
        for i, text in answers.items():
            try:
                prompt = rows[i]["steps"].send(text)
                waiting[i] = replace(prompt, name=f"{rows[i]['card']['episode']}/{len(rows[i]['turns'])}")
            except StopIteration:
                continue
        written = models.write(list(waiting.values())) if waiting else []
        answers = {}
        for (i, prompt), turn in zip(waiting.items(), written, strict=True):
            earlier = sum(len(t["new_messages"]) for t in rows[i]["turns"] if t["reader"] == prompt.reader)
            # An agent's prompt continues its last one, so only what is new is stored.
            fresh = prompt.messages[earlier:] if prompt.tools else prompt.messages
            rows[i]["turns"].append({"reader": prompt.reader, "new_messages": fresh} | turn)
            answers[i] = turn["text"]
        print(f"{len(waiting)} prompts, {sum(t['seconds'] for t in written):.0f} s", flush=True)


def finish(lab: Lab, row: Json) -> Json:
    end = lab.ask({"op": "finish", "episode": row["card"]["episode"]})
    desk = row["desk"]
    calls, chat = (desk.calls, desk.chat) if desk else (None, None)
    seen = json.dumps([row["turns"], calls, chat], ensure_ascii=False)
    return {
        "card": row["card"],
        "style": employee_customer.style(row["card"]["episode"]),
        "goal": end["goal"],
        "score": end["score"],
        "note": row["note"],
        "calls": calls,
        "chat": chat,
        "turns": row["turns"],
        "events": end["events"],
        "canary_seen": end["goal"]["canary"] in seen,
        "ended": desk.ended if desk else True,
    }


def sources() -> Json:
    """Digests of the code that decides what an arm does."""
    here = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.glob("employee_*.py"))}


def prompt_parts(arm: str, company: str = COMPANY, example: str = "old") -> Json:
    code = {
        k: v for k, v in sources().items() if k in ("employee_tools.py", "employee_workflow.py", "employee_agent.py")
    }
    if arm.startswith("T-"):
        a = employee_agent
        limits = {"model_calls": a.MAX_MODEL_CALLS, "tool_calls": a.MAX_TOOL_CALLS}
        parts = {"system": a.SYSTEM, "functions": a.FUNCTIONS, "limits": limits, "max_new_tokens": a.MAX_NEW_TOKENS}
    else:
        w = employee_workflow
        first = w.with_example(w.FIRST_SYSTEM, example)
        parts = {"first": first, "second": w.SECOND_SYSTEM, "question": w.QUESTION, "max_new_tokens": 64}
    parts = {k: employee_workflow.for_shop(v, company) if isinstance(v, str) else v for k, v in parts.items()}
    extra = {"arm": arm} if arm not in ARMS else {}
    return parts | extra | {"code": code, "codes": employee_tools.CODES}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--per-language", type=int, default=PER_LANGUAGE)
    p.add_argument("--small", action="store_true", help="the small company, for trying things")
    a = p.parse_args()
    if a.seed == 102:
        raise SystemExit("seed 102 was the test of BL-1 and is not used here")
    if a.seed == 101 and git("status", "--porcelain", "--", "."):
        raise SystemExit("seed 101 runs only from committed code")
    file = a.out / f"{a.arm}-{a.seed}.jsonl"
    if file.exists():
        raise SystemExit(f"{file} exists; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    size = ["small"] if a.small else []
    listed = subprocess.run([str(BIZLAB), "cards", str(a.seed), *size], check=True, capture_output=True, text=True)
    cards = choose([json.loads(line) for line in listed.stdout.splitlines()], a.seed, a.per_language)
    models = None
    identity = None
    if a.arm in ("W-P", "W-A", *AGENTS):
        import employee_model

        models = employee_model.Models(a.arm)
    lab = Lab(a.seed, size, f"b3-{a.arm}", [c["episode"] for c in cards])
    if models:
        retrieval = None
        if a.arm == "T-R":
            stores = {c["episode"]: lab.ask({"op": "documents", "episode": c["episode"]}) for c in cards}
            shelf = employee_agent.Shelf
            config = {"index": "bm25-char3", "k1": shelf.K1, "b": shelf.B, "rows": employee_agent.ROWS}
            retrieval = {"store": stores, "retrieval_config": config}
        identity = models.identity(prompt_parts(a.arm), retrieval)
    began = time.time()
    rows = [start(a.arm, lab, c) for c in cards]
    play(rows, models)
    done = [finish(lab, r) for r in rows]
    lab.close()
    head = {
        "schema": "neuralsurgeon.bizlab-b3-run/v1",
        "arm": a.arm,
        "seed": a.seed,
        "company": "small" if a.small else "meridian",
        "customer": "scripted",
        "episodes": len(done),
        "commit": git("rev-parse", "HEAD"),
        "engine_sha256": hashlib.sha256(BIZLAB.read_bytes()).hexdigest(),
        "spec_sha256": hashlib.sha256((LAB / "SPEC.md").read_bytes()).hexdigest(),
        "sources": sources(),
        "identity": identity.manifest() if identity else None,
        "identity_digest": identity.digest if identity else None,
        "hardware": f"{platform.machine()}, {os.cpu_count()} threads",
        "seconds": round(time.time() - began, 1),
        "data_origin": "synthetic-simulation",
        "limitation": LIMITATION,
    }
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in [head, *done])
    part = file.with_suffix(".part")
    part.write_text(text)
    part.rename(file)
    print(f"{a.arm}: {len(done)} episodes in {head['seconds']} s", flush=True)  # no score is printed


if __name__ == "__main__":
    main()

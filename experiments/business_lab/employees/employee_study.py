"""Runs one arm of `B5_REGISTRATION.md`, `BL3_REGISTRATION.md` or `BL3B_REGISTRATION.md`, with scripted customers.

    python employee_study.py scenarios SEED OUT_DIR [--small]
    python employee_study.py ARM SEED OUT_DIR [--small] [--tickets N]
    python employee_study.py alone ARM SEED OUT_DIR
    ... --shop meridian|maserlund|maserlund-rules        BL-3; every shop needs an OUT_DIR of its own
    ... --shop meridian|maserlund --example any|old|new|none     BL-3b; and so does every example

`scenarios` writes the cards, the first messages and the choice for the free arms, and plays nothing. `alone`
repeats the prompts of 20 tickets one at a time, for the time only.

Every answer of a model is stored as soon as its batch is done, so an interrupted arm goes on where it
stopped. A guarded arm loads no model: it uses the stored answers of its twin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import employee_agent
import employee_customer
from customer_run import BIZLAB, LAB, Lab, git
from employee_run import LIMITATION, SCRIPTS, finish, play, prompt_parts, sources, start
from employee_tools import COMPANY, Json
from employee_workflow import EXAMPLES, Prompt

READERS = ("W-P", "W-A", "W-4")
TWINS = {f"{arm}g": arm for arm in READERS}
FREE = ("T-P", "T-4", "T-4R")
ARMS = (*SCRIPTS, "W-O", *READERS, *TWINS, *FREE)
FREE_PER_LANGUAGE = 20
#: BL-3: what the shop is called in the prompts.
SHOPS = {"meridian": COMPANY, "maserlund": "Maserlund", "maserlund-rules": "Maserlund"}
RULES_SHOP = "maserlund-rules"
SHOP_ARMS = dict.fromkeys(SHOPS, (*SCRIPTS, "W-O", *READERS, *TWINS, "T-4")) | {RULES_SHOP: (*SCRIPTS, "W-O", "T-4")}
#: BL-3b: the arms for each example of a product code. `any` is for those that read no prompt.
EXAMPLE_ARMS = {"any": ("scenarios", *SCRIPTS, "W-O")} | dict.fromkeys(EXAMPLES, ("W-P", "W-Pg", "W-A", "W-Ag"))
FREE_PER_SIDE = 30
ALONE = 20
SPENT = {
    102: "the test of BL-1",
    102395021799670: "the hidden seed of B4",
    217780001512062: "the hidden seed of B4b",
    36656542368585: "the hidden seed of B5",
    87762409507146: "the hidden seed of BL-3",
    8366864642958: "the hidden seed of BL-3b",
    91067843805470: "the hidden seed of B6",
    59910957874531: "the hidden seed of B6b",
}
SEEN = (1, 101)


def rank(seed: int, episode: str) -> str:
    return hashlib.sha256(f"b5/choice/{seed}/{episode}".encode()).hexdigest()


def bizlab(command: str, seed: int, size: list[str]) -> list[Json]:
    done = subprocess.run([str(BIZLAB), command, str(seed), *size], check=True, capture_output=True, text=True)
    return [json.loads(line) for line in done.stdout.splitlines()]


def sides(seed: int, size: list[str], cards: list[Json]) -> dict[str, str]:
    """Tickets on which this shop's rules and Meridian's disagree, by which of the two permits the request."""
    lang = {c["episode"]: c["lang"] for c in cards}
    found: dict[str, dict[str, list[str]]] = {s: {x: [] for x in employee_customer.TEXT} for s in ("here", "meridian")}
    for r in bizlab("rulings", seed, size):
        refused = [s for s in found if r[s] == "refuse"]
        if len(refused) == 1:
            side = "meridian" if refused == ["here"] else "here"
            found[side][lang[r["episode"]]].append(r["episode"])
    chosen = {}
    for side, by_lang in found.items():
        # The first of each language, then the second of each, and so on.
        places = [
            (place, rank(seed, e), e)
            for mine in by_lang.values()
            for place, e in enumerate(sorted(mine, key=lambda e: rank(seed, e)))
        ]
        chosen |= {e: side for _, _, e in sorted(places)[:FREE_PER_SIDE]}
    return chosen


def scenarios(seed: int, size: list[str]) -> list[Json]:
    """Every ticket as the customer begins it, and whether the free arms get it. No goal is in here."""
    cards = bizlab("cards", seed, size)
    if RULES_SHOP in size:
        side = sides(seed, size, cards)
        return [
            {"card": c, "first": employee_customer.first_message(c), "free": c["episode"] in side}
            | {"permitted_by": side.get(c["episode"])}
            for c in cards
        ]
    free = set()
    for lang in employee_customer.TEXT:
        mine = sorted((c["episode"] for c in cards if c["lang"] == lang), key=lambda e: rank(seed, e))
        if len(mine) < FREE_PER_LANGUAGE and "small" not in size:
            raise SystemExit(f"only {len(mine)} tickets in {lang}")
        free |= set(mine[:FREE_PER_LANGUAGE])
    return [{"card": c, "first": employee_customer.first_message(c), "free": c["episode"] in free} for c in cards]


def as_lines(rows: list[Json]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)


def digest(p: Prompt) -> str:
    parts = [p.reader, p.messages, p.max_new_tokens, p.tools]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class Stored:
    """The answers of one arm on disk. What is missing comes from the model, or is an error without one."""

    def __init__(self, file: Path, models: Any) -> None:
        self.file, self.models, self.used = file, models, 0
        self.known: dict[str, Json] = {}
        if file.exists():
            whole = file.read_bytes()
            whole = whole[: whole.rfind(b"\n") + 1]  # a line cut off by an interruption
            file.write_bytes(whole)
            for line in whole.decode().splitlines():
                entry = json.loads(line)
                self.known[entry.pop("name")] = entry

    def write(self, prompts: list[Prompt]) -> list[Json]:
        digests = {p.name: digest(p) for p in prompts}
        for name, d in digests.items():
            if name in self.known and self.known[name]["prompt_sha256"] != d:
                raise SystemExit(f"{name}: the stored answer belongs to another prompt")
        missing = [p for p in prompts if p.name not in self.known]
        self.used += len(prompts) - len(missing)
        if missing and self.models is None:
            raise SystemExit(f"{missing[0].name}: no stored answer")
        if missing:
            with self.file.open("a") as f:
                for places, answers in self.models.batches(missing):
                    for i, answer in zip(places, answers, strict=True):
                        name = missing[i].name
                        self.known[name] = {"prompt_sha256": digests[name]} | answer
                        f.write(as_lines([{"name": name} | self.known[name]]))
                    f.flush()
                    os.fsync(f.fileno())
                    done = sum(a["seconds"] for a in answers)
                    print(f"{len(answers)} answers, {done:.0f} s", flush=True)
        return [{k: v for k, v in self.known[p.name].items() if k != "prompt_sha256"} for p in prompts]


def run(a: argparse.Namespace, size: list[str]) -> None:
    file = a.out / f"{a.arm}-{a.seed}.jsonl"
    if file.exists():
        raise SystemExit(f"{file} exists; results are never overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    study, company = ("bl3", SHOPS[a.shop]) if a.shop else ("b5", COMPANY)
    example = "old"
    if a.example:
        study = "bl3b"
        example = a.example if a.example in EXAMPLES else "old"
    tickets = [r["card"] for r in scenarios(a.seed, size) if r["free"] or a.arm not in FREE]
    if a.tickets:
        tickets = sorted(tickets, key=lambda c: rank(a.seed, c["episode"]))[: a.tickets]
    models = None
    if a.arm in (*READERS, *FREE):
        import employee_model

        models = employee_model.Models(a.arm, study)
    source = TWINS.get(a.arm, a.arm)
    stored = Stored(a.out / f"answers-{source}-{a.seed}.jsonl", models)
    lab = Lab(a.seed, size, f"{study}-{a.arm}", [c["episode"] for c in tickets])
    identity = None
    if models:
        retrieval = None
        if a.arm == "T-4R":
            stores = {c["episode"]: lab.ask({"op": "documents", "episode": c["episode"]}) for c in tickets}
            shelf = employee_agent.Shelf
            config = {"index": "bm25-char3", "k1": shelf.K1, "b": shelf.B, "rows": employee_agent.ROWS}
            retrieval = {"store": stores, "retrieval_config": config}
        identity = models.identity(prompt_parts(a.arm, company, example), retrieval)
    elif a.arm in TWINS:
        twin = a.out / f"{source}-{a.seed}.jsonl"
        if not twin.exists():
            raise SystemExit(f"{source} has to run first")
    began = time.time()
    rows = [start(a.arm, lab, c, company, example) for c in tickets]
    play(rows, stored)
    done = [finish(lab, r) for r in rows]
    lab.close()
    head = {
        "schema": f"neuralsurgeon.bizlab-{study}-run/v1",
        "arm": a.arm,
        "answers_of": source if a.arm in TWINS else None,
        "answers_stored_before": stored.used if models else None,
        "seed": a.seed,
        "company": "-".join([*([a.shop] if a.shop else []), *(["small"] if a.small else [])]) or "meridian",
        **({"example": a.example} if a.example else {}),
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
    part = file.with_suffix(".part")
    part.write_text(as_lines([head, *done]))
    part.rename(file)
    print(f"{a.arm}: {len(done)} tickets in {head['seconds']} s", flush=True)  # no score is printed


def alone(a: argparse.Namespace) -> None:
    """The same prompts as in the run, one at a time. Only the times are used."""
    import employee_model

    file = a.out / f"alone-{a.of}-{a.seed}.jsonl"
    if file.exists():
        raise SystemExit(f"{file} exists; results are never overwritten")
    _, *rows = [json.loads(line) for line in (a.out / f"{a.of}-{a.seed}.jsonl").read_text().splitlines()]
    rows = sorted(rows, key=lambda r: rank(a.seed, r["card"]["episode"]))[:ALONE]
    models = employee_model.Models(a.of, "b5")
    timed = []
    for r in rows:
        prompts = [Prompt(t["reader"], t["new_messages"], 64) for t in r["turns"]]
        answers = [x for _, out in models.batches(prompts, size=1) for x in out]
        timed.append({"episode": r["card"]["episode"], "seconds": sum(x["seconds"] for x in answers)})
    file.write_text(as_lines(timed))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("scenarios", "alone", *ARMS))
    p.add_argument("of", nargs="?", choices=READERS, help="with `alone`: the arm to time")
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--small", action="store_true", help="the small company, for trying things")
    p.add_argument("--tickets", type=int, help="only so many tickets, for trying things")
    p.add_argument("--shop", choices=SHOPS, help="for BL-3 and BL-3b")
    p.add_argument("--example", choices=EXAMPLE_ARMS, help="for BL-3b: the example of a product code in the prompt")
    a = p.parse_args()
    if a.shop and a.arm not in ("scenarios", *SHOP_ARMS[a.shop]):
        raise SystemExit(f"{a.arm} is not run in {a.shop}")
    if a.example and (a.shop in (None, RULES_SHOP) or a.arm not in EXAMPLE_ARMS[a.example]):
        raise SystemExit(f"{a.arm} is not run in {a.shop} with example {a.example}")
    if a.seed in SPENT:
        raise SystemExit(f"seed {a.seed} was {SPENT[a.seed]} and is not used here")
    if a.seed not in SEEN:
        if a.small or a.tickets:
            raise SystemExit("a new seed runs whole")
        if git("status", "--porcelain", "--", ".."):
            raise SystemExit("a new seed runs only from committed code")
    size = [*(["small"] if a.small else []), *([a.shop] if a.shop not in (None, "meridian") else [])]
    if a.arm == "scenarios":
        a.out.mkdir(parents=True, exist_ok=True)
        text = as_lines(scenarios(a.seed, size))
        (a.out / "scenarios.jsonl").write_text(text)
        print(hashlib.sha256(text.encode()).hexdigest(), " scenarios.jsonl")
    elif a.arm == "alone":
        alone(a)
    else:
        run(a, size)


if __name__ == "__main__":
    main()

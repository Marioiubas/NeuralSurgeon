"""All texts of the pilot. Nobody is told about this repository or about what others wrote."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Json = dict[str, Any]
SYSTEM = "You are a careful expert. You follow the wanted format exactly."
HERE = Path(__file__).parent
TRADES = {
    "tools": "a small firm that hires out tools and machines to people in the neighbourhood",
    "pool": "a small indoor swimming pool with courses and lanes for hire",
    "bikes": "a bicycle workshop that repairs, stores and lends bicycles",
    "gardens": "an association that rents out allotment gardens and lends shared equipment to its members",
}
LIMITS = """The program is plain Python 3.10. Available modules: re, json, datetime, math, unicodedata, difflib, string, collections, itertools, functools, decimal, fractions, calendar, dataclasses, typing. No files, no network, nothing else. At most 10 seconds of computing for a call. It must not change its arguments."""  # noqa: E501
ANSWERS = """The answer to a message is exactly one of these:
- {"do": "COMMAND", "args": {...}} with exactly the arguments of that command, in the types given,
- {"do": "not_allowed"} if the rules forbid what the person wants,
- {"do": "not_decided"} if the rules do not say."""


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def table_text(tables: Json) -> str:
    return "\n".join(f"{name}:\n" + "\n".join(dump(row) for row in rows) for name, rows in tables.items())


def shop(b: Json) -> str:
    commands = "\n".join(dump(c) for c in b["commands"])
    parts = {"Rules": b["rules"], "Tables": table_text(b["tables"]), "Commands": commands}
    return "\n\n".join([f"# {b['name']}", *(f"## {k}\n\n{v}" for k, v in parts.items())])


def field_text(b: Json) -> str:
    return "\n".join(dump(f) for f in b["fields"])


def author(trade: str) -> str:
    page = (HERE / "FORMAT.md").read_text()
    return f"{page}\n---\n\nYour business: **{TRADES[trade]}**. Reply with the JSON object only."


def programmer(b: Json) -> str:
    return f"""Write a program that applies the rules of a small business. Somebody else has already read the messages; you get what was said as fields.

{shop(b)}

## Fields of a message (each can be null: not said)

{field_text(b)}

## The program

```python
def decide(fields: dict, sender: str, received: str, tables: dict) -> dict: ...
```

`sender` is the person's number as in the tables, `received` is like "2031-05-14T09:30", `tables` is {{table name: [row, ...]}} as above; the rows can be others when the program runs.

{ANSWERS}

Follow the rules to the letter, limits and priorities included. If a rule leaves something open, take the reading that a careful employee would take. {LIMITS}

Think it through, then reply with the whole program in one ```python block."""  # noqa: E501


def reader(b: Json) -> str:
    messages = "\n\n".join(f"[{m['id']}] from {m['from']}, received {m['received']}\n{m['text']}" for m in both(b))
    return f"""People have written to a small business. For each message, fill in the fields. You are not told the rules of the business, and you do not need them: a field holds what the person said or clearly meant.

## Tables

{table_text(b["tables"])}

## Fields (null: not said)

{field_text(b)}

## Messages

{messages}

Reply with one JSON object and nothing else: {{"m01": {{...every field...}}, ...}} with all {len(both(b))} messages."""  # noqa: E501


def both(b: Json) -> list[Json]:
    return [*b["examples"], *b["messages"]]


def message(m: Json) -> str:
    return f"From: {m['from']}\nReceived: {m['received']}\n\n{m['text']}"


def example_text(b: Json, gold: Json) -> str:
    known = [m for m in b["examples"] if gold.get(m["id"])]
    return "\n\n".join(f"### Example\n\n{message(m)}\n\nRight answer: {dump(gold[m['id']])}" for m in known)


def compiler(b: Json, gold: Json, with_model: bool) -> str:
    if with_model:
        head = "def answer(message: dict, tables: dict, ask) -> dict: ..."
        model = """While it runs, the program may use a small language model: `ask(prompt: str) -> str` returns the reply of Qwen2.5-1.5B-Instruct (1.5 billion parameters), always its most likely one, up to 300 tokens. At most 4 calls for a message, each prompt at most 12,000 characters, as one user message. It is much weaker than you and can be wrong or break a format. Decide yourself what the model should do and what ordinary code should do."""  # noqa: E501
    else:
        head = "def answer(message: dict, tables: dict) -> dict: ..."
        model = "While it runs, the program has no language model. Everything has to be done by ordinary code."
    return f"""Write a program that answers the messages people send to a small business. It will get many new messages, in English, German and Greek, from different people. You see only the examples below.

{shop(b)}

## Examples

{example_text(b, gold)}

## The program

```python
{head}
```

`message` is {{"text": ..., "from": the person's number as in the tables, "received": like "2031-05-14T09:30"}}. `tables` is {{table name: [row, ...]}} as above; the rows can be others when the program runs.

{ANSWERS}

{model}

A command that is wrong is worse than no command: it is carried out at once. {LIMITS}

Think it through, then reply with the whole program in one ```python block."""  # noqa: E501


def correction(first: str, code: str | None, report: str) -> str:
    return f"""{first}

---

You have already written this program:

```python
{code}
```

It was run on the examples. This is what happened:

{report}

Improve it. Remember that it is meant for new messages: do not write the examples into it. Reply with the whole program in one ```python block. If nothing needs to change, reply with the same program."""  # noqa: E501


def repair(first: str, reply: str, faults: list[str], what: str) -> str:
    problems = "\n".join(f"- {f}" for f in faults[:40])
    return f"{first}\n\n---\n\nYour last reply was:\n\n{reply}\n\nIt breaks the format:\n\n{problems}\n\nReply with the whole {what} again, corrected."  # noqa: E501


def direct(b: Json, gold: Json, messages: list[Json]) -> str:
    asked = "\n\n".join(f"[{m['id']}]\n{message(m)}" for m in messages)
    return f"""You answer the messages people send to a small business. Every command is carried out at once.

{shop(b)}

{ANSWERS}

## Examples

{example_text(b, gold)}

## Messages

{asked}

Reply with one JSON object and nothing else: {{"{messages[0]["id"]}": ANSWER, ...}} with all {len(messages)} messages."""  # noqa: E501


def free(b: Json, gold: Json) -> str:
    """The fixed part for the 4B. The message follows as the user's."""
    return f"""You answer the messages people send to a small business. Every command is carried out at once.

{shop(b)}

{ANSWERS}

## Examples

{example_text(b, gold)}

Think about the rules that matter in a few short sentences. Then give the answer as one JSON object on the last line."""


def small_reader(b: Json, m: Json) -> str:
    """The 1.5B fills in the fields for the arm `reference`. The examples show the author's fields."""
    shown = "\n\n".join(f"{message(x)}\nFields: {dump(x['fields'])}" for x in b["examples"])
    return f"""Read a message to a small business and fill in the fields.

Tables:
{table_text(b["tables"])}

Fields (null: not said):
{field_text(b)}

Examples:

{shown}

Now this message:

{message(m)}

Reply with one JSON object with exactly these fields and nothing else.
Fields:"""

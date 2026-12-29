"""All texts of the compiler in small steps. The same for every business; nobody is told about this repository."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "pilot")]
from ncc_prompts import ANSWERS, LIMITS, dump, message, shop, table_text  # noqa: E402

Json = dict[str, Any]
BLOCK = "```"
SMALL = """This part may ask a small language model once for each message: `ask(prompt: str) -> str` returns the reply of Qwen2.5-1.5B-Instruct (1.5 billion parameters), always its most likely one, up to 300 tokens. The prompt has at most 12,000 characters and is sent as one user message. The small model is much weaker than you: it can be wrong or break a format. Give it a simple task, and check with ordinary code what it says."""  # noqa: E501


def room(limit: int) -> str:
    return (
        f"Your whole reply, thinking included, has room for about {limit:,} tokens. A longer reply is lost completely. "
        "So do not try to make it perfect: think briefly, and leave enough room for the answer itself."
    )


def field_lines(fields: list[Json]) -> str:
    return "\n".join(dump(f) for f in fields)


def answered(examples: list[Json], gold: Json) -> str:
    return "\n\n".join(f"### {m['id']}\n\n{message(m)}\n\nRight answer: {dump(gold[m['id']])}" for m in examples)


def read(examples: list[Json], values: Json) -> str:
    return "\n\n".join(f"### {m['id']}\n\n{message(m)}\n\nFields: {dump(values[m['id']])}" for m in examples)


# ---------------------------------------------------------------- 1 and 2: the frame


def fields(b: Json, examples: list[Json], gold: Json, limit: int) -> str:
    return f"""A small business gets messages from people, in English, German and Greek. A program will answer them in two stages: first it reads a message and fills in **fields**, then it applies the rules to the fields. Your task is only the bridge between the two: the list of fields.

{shop(b)}

{ANSWERS}

## Examples

{answered(examples, gold)}

## What to write

4 to 9 fields that together hold everything in a message that can matter for the answer. Who wrote the message and when it was received is known anyway and needs no field.

- A field holds what the person said or clearly meant, never a conclusion from the rules.
- `type` is `text`, `integer`, `boolean`, `date` (YYYY-MM-DD) or `time` (HH:MM). For a `text` that can only be one of a few words, give them as `values`.
- Things from the tables are given by their id.
- Every field can be null: not said, or not relevant.
- One field says what the person wants, with a value for everything that the rules do not decide.
- `about` says in one to three sentences what the field means, when it is null, and how words like "tomorrow" are counted. Somebody who has not seen the rules must be able to fill it in.

Then fill in the fields for each of the {len(examples)} examples, so that the rules lead from them to the right answer.

Reply with one JSON object and nothing else:

{{"fields": [{{"name": "...", "type": "text", "values": ["...", "..."], "about": "..."}}, ...], "examples": {{"{examples[0]["id"]}": {{...every field...}}, ...}}}}

`values` is left out where any value is possible. {room(limit)}"""  # noqa: E501


RULES_HEAD = """def decide(fields: dict, sender: str, received: str, tables: dict) -> dict: ..."""
RULES_ARGS = """`fields` has every field, each can be null. `sender` is the person's number as in the tables, `received` is like "2031-05-14T09:30", `tables` is {table name: [row, ...]} as above; the rows can be others when the program runs."""  # noqa: E501


def rules(b: Json, frame: Json, limit: int) -> str:
    return f"""Write a program that applies the rules of a small business. Somebody else reads the messages; you get what was said as fields.

{shop(b)}

## Fields of a message

{field_lines(frame["fields"])}

## The program

{BLOCK}python
{RULES_HEAD}
{BLOCK}

{RULES_ARGS}

{ANSWERS}

Follow the rules to the letter, limits and priorities included. A command that is wrong is worse than no command: it is carried out at once. {LIMITS}

Reply with the whole program in one {BLOCK}python block. {room(limit)}"""  # noqa: E501


def frame_correction(
    b: Json, examples: list[Json], gold: Json, frame: Json, code: str | None, report: str, limit: int
) -> str:
    program = f"{BLOCK}python\n{code}\n{BLOCK}" if code else "(there is none yet)"
    return f"""A program answers the messages people send to a small business in two stages: first a message is read into fields, then the rules are applied to the fields. The fields, their values for a few examples and the rules program exist. On some examples the program does not give the right answer. Find out why and correct what is wrong: the fields, the values, the program, or several of them.

{shop(b)}

{ANSWERS}

## Examples

{answered(examples, gold)}

## Fields, and their values for the examples

{BLOCK}json
{dump(frame)}
{BLOCK}

## The program

{RULES_ARGS}

{program}

## What happened when it ran on the values of the examples

{report}

## Your reply

- If the program has to change: the whole program in one {BLOCK}python block, with the same function `{RULES_HEAD}`
- If fields or values have to change: the whole JSON object, with all fields and all examples, in one {BLOCK}json block.

The program is meant for new messages: do not write the examples into it. A field holds what the person said, never a conclusion from the rules. {LIMITS} {room(limit)}"""  # noqa: E501


# ---------------------------------------------------------------- 3 and 4: the reading


def reading_task(b: Json, examples: list[Json], frame: Json) -> str:
    return f"""People write messages to a small business, in English, German and Greek. A program has to read each message and fill in some fields. What the business does with them is not your concern.

## Tables

{table_text(b["tables"])}

## Fields (null: not said, or not relevant)

{field_lines(frame["fields"])}

## Examples

Only a few. The program will get many new messages from different people, who say the same things in other ways: short or rambling, with typing errors, without accents, with a story around the actual matter, naming things indirectly, or taking something back within the message.

{read(examples, frame["examples"])}"""  # noqa: E501


def plan(b: Json, examples: list[Json], frame: Json, with_model: bool, limit: int) -> str:
    if with_model:
        choice = """Each part is done in one of two ways: by ordinary code alone (`"by": "code"`), or by code that may ask a small language model once for each message (`"by": "model"`). That is Qwen2.5-1.5B-Instruct (1.5 billion parameters), always its most likely reply, up to 300 tokens, for a prompt of at most 12,000 characters. It is much weaker than you, can be wrong or break a format, and is slow. Decide for each part what is better."""  # noqa: E501
        form = '{"parts": [{"fields": ["...", ...], "by": "model", "how": "one to three sentences"}, ...]}'
    else:
        choice = "Every part is done by ordinary code."
        form = '{"parts": [{"fields": ["...", ...], "how": "one to three sentences"}, ...]}'
    return f"""{reading_task(b, examples, frame)}

## Your task

Do not write the program. Divide the reading into **at most 4 parts**. Each part fills in some of the fields, and every field belongs to exactly one part. Each part will be written by somebody else, separately. They run in your order, and a later part gets the values that the earlier ones have found.

{choice}

`how` tells the writer of the part how to go about it.

Reply with one JSON object and nothing else:

{form}

{room(limit)}"""  # noqa: E501


def part_head(with_model: bool) -> str:
    return f"def read(message: dict, tables: dict, known: dict{', ask' if with_model else ''}) -> dict: ..."


def part(b: Json, examples: list[Json], frame: Json, parts: list[Json], n: int, limit: int) -> str:
    mine = parts[n]
    with_model = mine["by"] == "model"
    before = [f for p in parts[:n] for f in p["fields"]]
    lines = "\n".join(
        f"{i}. {', '.join(p['fields'])}{'   <- your part' if i == n + 1 else ''}\n   {p['how']}"
        for i, p in enumerate(parts, 1)
    )
    known = (
        f"`known` has the values of {', '.join(before)} that the earlier parts have found; they can be null or wrong."
        if before
        else "`known` is empty, because your part is the first."
    )
    return f"""{reading_task(b, examples, frame)}

## Your task

The reading is divided into parts, which are written separately and run in this order:

{lines}

Write only part {n + 1}. It fills in: {", ".join(mine["fields"])}.

{BLOCK}python
{part_head(with_model)}
{BLOCK}

`message` is {{"text": ..., "from": the person's number as in the tables, "received": like "2031-05-14T09:30"}}. `tables` is {{table name: [row, ...]}} as above; the rows can be others when the program runs. {known} The answer is an object with exactly the fields of your part.

{SMALL if with_model else "Everything in this part is done by ordinary code."}

A wrong value is worse than null. {LIMITS}

Reply with the whole part in one {BLOCK}python block. {room(limit)}"""  # noqa: E501


def part_correction(first: str, code: str | None, report: str) -> str:
    if code is None:
        return f"{first}\n\n---\n\nYour last reply to this was lost: {report} Write a simpler part this time."
    return f"""{first}

---

You have already written this part:

{BLOCK}python
{code}
{BLOCK}

It was run on the examples. This is what happened:

{report}

Improve it. It is meant for new messages: do not write the examples into it. Reply with the whole part in one {BLOCK}python block."""  # noqa: E501


def repeat(first: str, faults: list[str]) -> str:
    problems = "\n".join(f"- {f}" for f in faults[:20])
    return f"{first}\n\n---\n\nYour last reply to this could not be used:\n\n{problems}\n\nReply again."


# ---------------------------------------------------------------- the arms that ask the compiler's model


def strong_reader(b: Json, examples: list[Json], frame: Json, messages: list[Json], limit: int) -> str:
    asked = "\n\n".join(f"### {m['id']}\n\n{message(m)}" for m in messages)
    return f"""People have written messages to a small business. For each message, fill in the fields. You are not told the rules of the business, and you do not need them.

## Tables

{table_text(b["tables"])}

## Fields (null: not said, or not relevant)

{field_lines(frame["fields"])}

## Examples

{read(examples, frame["examples"])}

## Messages

{asked}

Reply with one JSON object and nothing else: {{"{messages[0]["id"]}": {{...every field...}}, ...}} with all {len(messages)} messages. {room(limit)}"""  # noqa: E501

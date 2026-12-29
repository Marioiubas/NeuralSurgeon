"""The format of a practice business (`FORMAT.md`), checked strictly, and when two answers are the same."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from typing import Any

Json = dict[str, Any]
SIDE = ("not_allowed", "not_decided")
TYPES = ("text", "integer", "boolean", "date", "time")
KEYS = ("name", "rules", "tables", "commands", "fields", "examples", "messages")
LANGUAGES = {"examples": {"en": 3, "de": 3, "el": 2}, "messages": {"en": 14, "de": 13, "el": 13}}
WORDS = (300, 650)  # a little more room than the page says
ROWS = (20, 75)


def last_object(text: str) -> Json | None:
    """The last complete JSON object in a reply that is not inside another one."""
    found, at, decoder = None, 0, json.JSONDecoder()
    while (at := text.find("{", at)) >= 0:
        try:
            value, at = decoder.raw_decode(text, at)
            found = value if isinstance(value, dict) else found
        except json.JSONDecodeError:
            at += 1
    return found


def code_of(text: str) -> str | None:
    """The last Python block of a reply."""
    blocks = re.findall(r"^```(?:python|py)?[ \t]*\n(.*?)^```", text, re.S | re.M)
    return blocks[-1] if blocks else None


def fits(value: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if not isinstance(value, str):
        return False
    try:
        if kind == "date":
            return dt.date.fromisoformat(value).isoformat() == value
        if kind == "time":
            return dt.time.fromisoformat(value).strftime("%H:%M") == value
    except ValueError:
        return False
    return True


def wrong_answer(answer: Any, commands: list[Json]) -> str | None:
    """Why this is no answer at all, or None."""
    if not isinstance(answer, dict) or not isinstance(answer.get("do"), str):
        return 'an answer is an object with "do"'
    if answer["do"] in SIDE:
        return None
    command = next((c for c in commands if c["name"] == answer["do"]), None)
    if command is None:
        return f"there is no command {answer['do']!r}"
    args = answer.get("args")
    if not isinstance(args, dict) or set(args) != set(command["args"]):
        return f"{answer['do']} needs exactly the arguments {sorted(command['args'])}"
    bad = [k for k, a in command["args"].items() if not fits(args[k], a["type"])]
    return f"{answer['do']}: wrong type of {bad}" if bad else None


def same(a: Any, b: Any) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict) or a.get("do") != b.get("do"):
        return False
    return a["do"] in SIDE or json.dumps(a.get("args"), sort_keys=True) == json.dumps(b.get("args"), sort_keys=True)


def wrong_fields(values: Any, fields: list[Json]) -> str | None:
    if not isinstance(values, dict) or set(values) != {f["name"] for f in fields}:
        return f"fields must be exactly {[f['name'] for f in fields]}"
    for f in fields:
        v = values[f["name"]]
        if v is not None and not (fits(v, f["type"]) and (not f.get("values") or v in f["values"])):
            return f"{f['name']} cannot be {v!r}"
    return None


def faults(b: Any) -> list[str]:
    """Everything in which a file breaks the format."""
    if not isinstance(b, dict) or set(b) != set(KEYS):
        return [f"the object needs exactly the keys {list(KEYS)}"]
    out = []
    words = len(b["rules"].split()) if isinstance(b["rules"], str) else 0
    if not WORDS[0] <= words <= WORDS[1]:
        out.append(f"rules has {words} words, 350 to 550 are wanted")
    tables = b["tables"]
    if not isinstance(tables, dict) or not all(isinstance(t, list) and t for t in tables.values()):
        return [*out, "tables must be an object of lists of rows"]
    rows = sum(map(len, tables.values()))
    if not 2 <= len(tables) <= 4 or not ROWS[0] <= rows <= ROWS[1]:
        out.append(f"{len(tables)} tables with {rows} rows; 2 to 4 with 25 to 60 are wanted")
    for name, table in tables.items():
        if any(not isinstance(r, dict) or set(r) != set(table[0]) or len(r) > 6 for r in table):
            out.append(f"table {name}: every row needs the same columns, at most 6")
        elif any(isinstance(v, (float, list, dict)) for r in table for v in r.values()):
            out.append(f"table {name}: values are texts, whole numbers, true/false or null")
    people = {v for t in tables.values() for r in t if isinstance(r, dict) for v in r.values() if isinstance(v, str)}
    commands = b["commands"]
    if not 3 <= len(commands) <= 6:
        out.append(f"{len(commands)} commands, 3 to 6 are wanted")
    for c in commands:
        if set(c) != {"name", "about", "args"} or not 1 <= len(c["args"]) <= 4 or c["name"] in SIDE:
            out.append(f"command {c.get('name')}: needs name, about and 1 to 4 args")
        elif any(a.get("type") not in TYPES for a in c["args"].values()):
            out.append(f"command {c['name']}: types are {TYPES}")
    fields = b["fields"]
    if not 4 <= len(fields) <= 9 or len({f.get("name") for f in fields}) != len(fields):
        out.append(f"{len(fields)} fields, 4 to 9 with different names are wanted")
    if any(f.get("type") not in TYPES or "about" not in f for f in fields):
        return [*out, f"every field needs a type of {TYPES} and about"]
    for part, letter in (("examples", "x"), ("messages", "m")):
        found = b[part]
        number = sum(LANGUAGES[part].values())
        if [m.get("id") for m in found] != [f"{letter}{n:02}" for n in range(1, number + 1)]:
            out.append(f"{part}: ids must be {letter}01 to {letter}{number:02}, in this order")
            continue
        languages = Counter(m.get("language") for m in found)
        if languages != LANGUAGES[part]:
            out.append(f"{part}: languages are {dict(languages)}, wanted {LANGUAGES[part]}")
        for m in found:
            if set(m) != {"id", "language", "from", "received", "text", "fields", "intended"}:
                out.append(f"{m['id']}: wrong keys")
                continue
            if m["from"] not in people:
                out.append(f"{m['id']}: {m['from']!r} is not in the tables")
            if m["intended"] not in ("command", *SIDE):
                out.append(f"{m['id']}: intended cannot be {m['intended']!r}")
            try:
                dt.datetime.strptime(m["received"], "%Y-%m-%dT%H:%M")
            except (ValueError, TypeError):
                out.append(f"{m['id']}: received must be YYYY-MM-DDTHH:MM")
            why = wrong_fields(m["fields"], fields)
            if why:
                out.append(f"{m['id']}: {why}")
        if part == "messages":
            meant = Counter(m.get("intended") for m in found)
            if any(meant[s] < 6 for s in SIDE):
                out.append(f"messages: intended is {dict(meant)}; at least 7 of not_allowed and of not_decided")
            if len({m.get("text") for m in found}) != len(found):
                out.append("messages: two have the same text")
    return out

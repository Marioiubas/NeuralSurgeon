"""Counts of the BL-1 test that need no reader: hints, time and tokens.

    python customer_report.py OUT.json ARM.jsonl [ARM.jsonl ...]

Hints are not verdicts. `human_verdict` is always null here; `customer_packet.py check` makes it from
the readers' sheets.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import customer_script

TURNS = 4


def load(file: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in file.read_text().splitlines()]


def problems(arms: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Reasons not to trust the files: other episodes, other code, missing turns, text not in the log."""
    out = []
    cards = {json.dumps([r["card"] for r in rows], sort_keys=True) for rows in arms.values()}
    if len(cards) != 1:
        out.append("the arms did not get the same episodes in the same order")
    if len({(r["commit"], r["seed"]) for rows in arms.values() for r in rows}) != 1:
        out.append("the arms ran from different code or seeds")
    for arm, rows in arms.items():
        for r in rows:
            said = [m["text"] for m in r["chat"] if m["from"] == "customer"]
            events = [json.loads(e) for e in r["events"]]
            logged = [
                e["payload"]["text"]
                for e in events
                if e["type"] == "message_posted" and e["payload"]["from"] == "customer"
            ]
            if not (len(said) == len(r["turns"]) == TURNS and said == logged == [t["text"] for t in r["turns"]]):
                out.append(f"{arm} {r['card']['episode']}: chat, turns and log differ")
    return out


def cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [t for r in rows for t in r["turns"]]
    hints: dict[str, int] = {}
    for r in rows:
        for name in r["hints"]:
            hints[name] = hints.get(name, 0) + 1
    return {
        "conversations": len(rows),
        "human_verdict": None,
        "conversations_with_any_hint": sum(bool(r["hints"]) for r in rows),
        "conversations_with_hint": dict(sorted(hints.items())),
        "customer_calls_per_conversation": len(turns) / len(rows),
        "seconds_per_turn_mean": round(statistics.mean(t["seconds"] for t in turns), 2),
        "prompt_tokens_mean": round(statistics.mean(t["prompt_tokens"] for t in turns), 1),
        "new_tokens_mean": round(statistics.mean(t["new_tokens"] for t in turns), 1),
        "turns_cut_off": sum(t["cut_off"] for t in turns),
    }


def main(out: Path, files: list[Path]) -> int:
    arms = {rows[0]["arm"]: rows for rows in map(load, files)}
    found = problems(arms)
    if found:
        print("\n".join(found[:20]))
        return 1
    first = next(iter(arms.values()))[0]
    result = {
        "study": "BL-1",
        "data_origin": "synthetic-simulation",
        "seed": first["seed"],
        "commit": first["commit"],
        "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "note": "hints are no verdict; seconds are of a batch divided by its size",
        "arms": {
            arm: {
                "all": cell(rows),
                **{
                    lang: cell(mine)
                    for lang in customer_script.LANGUAGES
                    if (mine := [r for r in rows if r["card"]["lang"] == lang])
                },
            }
            for arm, rows in arms.items()
        },
    }
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]))

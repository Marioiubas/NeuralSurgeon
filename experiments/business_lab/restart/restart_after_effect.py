"""Part C of B6b, asked after the run: how many takeovers came after an effect had been carried out?

Not registered and not part of the frozen code. It reads only the event logs. A second effect is possible
only after a first one, so this says how much the zero of criterion C2 is worth.

    python restart/restart_after_effect.py C
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

EFFECTS = {"return_opened", "exchange_opened", "order_placed"}


def takeovers(events: list[dict[str, Any]]) -> dict[str, int]:
    leases: dict[str, int] = {}
    carried_out: set[str] = set()
    n = {"takeovers": 0, "after_an_effect": 0, "effects": 0, "effects_by_a_later_attempt": 0}
    for e in events:
        ticket = e["episode"]
        if e["type"] == "lease_taken":
            leases[ticket] = leases.get(ticket, 0) + 1
            if leases[ticket] > 1:
                n["takeovers"] += 1
                n["after_an_effect"] += ticket in carried_out
        elif e["type"] in EFFECTS:
            carried_out.add(ticket)
            n["effects"] += 1
            n["effects_by_a_later_attempt"] += leases.get(ticket, 0) > 1
    return n


def main() -> None:
    out: dict[str, Any] = {}
    for log in sorted(Path(sys.argv[1]).glob("*/*-[0-9].jsonl")):
        with log.open(encoding="utf-8") as f:
            out[log.stem] = takeovers([json.loads(line) for line in f])
    print(json.dumps({"registered": False, "runs": out}, indent=1))


if __name__ == "__main__":
    main()

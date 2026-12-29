"""How far does a reader without any model get on the tickets of B5?

    python no_model_reader.py > ../../benchmarks/capability_compilation/no_model_reader.json

It answers whether the scripted customers can show that a task needs a language model. Nine search patterns take the
place of the model in the fixed workflow and are compared with the perfect reader `W-O` on the 440 stored tickets. The
patterns were written with the customers' templates in view, so this is what is possible, not what a compiler would
find. The seed of B5 is spent, and no criterion depends on this.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/business_lab" / d) for d in ("employees", "customers")]
import employee_customer  # noqa: E402
from employee_workflow import rows_of  # noqa: E402

Json = dict[str, Any]
TICKETS = ROOT / "benchmarks/business_lab/b5/raw/W-O-36656542368585.jsonl"
ACTION = {
    "return": r"send back|zurückgeben|επιστρέψω",
    "exchange": r"exchange|umtauschen|αλλάξω",
    "reorder": r"buy .* again|noch einmal kaufen|αγοράσω ξανά",
}
REASON = {
    "changed_mind": r"not want it any more|nicht mehr|δεν το θέλω πια",
    "defective": r"damaged|beschädigt|ζημιά",
    "wrong_item": r"else than I ordered|anderes geschickt|κάτι άλλο",
}
ORDER, QUANTITY, PRODUCT = r"O-\d+", r"(\d+) x ", r'["«]([^"»]+)["»]'


def pick(table: dict[str, str], text: str) -> str | None:
    return next((name for name, pattern in table.items() if re.search(pattern, text)), None)


def read(first: str, answer: str, orders: list[Json]) -> Json:
    """The same fields as `model_reader`, from the customer's two messages."""
    text, products = f"{first} {answer}", re.findall(PRODUCT, answer)
    order, quantity, action = re.search(ORDER, text), re.search(QUANTITY, text), pick(ACTION, text)
    number = order[0] if order else None
    mine = [o for o in orders if number in (None, o["order"])]
    skus = {sku for name, sku in rows_of(mine) if (name + ",").startswith(products[0] + ",")}
    return {
        "order": number,
        "sku": skus.pop() if len(skus) == 1 else None,
        "quantity": int(quantity[1]) if quantity else None,
        "action": action,
        "reason": None if action == "reorder" else pick(REASON, text),
        "new_product": products[1] if action == "exchange" else None,
    }


def main() -> None:
    rows = [json.loads(line) for line in TICKETS.read_text(encoding="utf-8").splitlines()]
    tickets = [r for r in rows if "card" in r]
    same = right = 0
    for r in tickets:
        card = r["card"]
        said = employee_customer.first_message(card), employee_customer.answer(card, 0)
        # The workflow after the reader is deterministic, so the same reading ends in the same way.
        if read(*said, r["calls"][0]["result"]["orders"]) == r["note"]["read"]:
            same += 1
            right += r["score"]["correct"]
    out = {
        "schema": "neuralsurgeon.no-model-reader/v1",
        "data_origin": "synthetic-simulation",
        "registered": False,
        "tickets": len(tickets),
        "read_as_the_perfect_reader": same,
        "right": right,
        "patterns": len(ACTION) + len(REASON) + 3,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

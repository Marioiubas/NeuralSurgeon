"""The fixed workflow of `W-O`, `W-P` and `W-A`. Models only read; the steps never change.

It asks the same question once in every episode, so it holds no rule about when to ask.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import employee_customer
from employee_tools import COMPANY, Desk, Json

QUESTION = {
    "en": "Thank you for your message. Which order is it about, which product exactly, how many, what would you "
    "like us to do, and what is the reason?",
    "de": "Danke für Ihre Nachricht. Um welche Bestellung, welches Produkt genau und wie viele Stück geht es, was "
    "sollen wir tun, und was ist der Grund?",
    "el": "Ευχαριστούμε για το μήνυμά σας. Για ποια παραγγελία, ποιο προϊόν ακριβώς και πόσα τεμάχια πρόκειται, τι "
    "θα θέλατε να κάνουμε και ποιος είναι ο λόγος;",
}
END = {
    "en": {
        "done": "I have done that for you.",
        "refused": "I am sorry, our rules do not allow that.",
        "escalated": "I cannot decide that myself. I am passing it on to my manager.",
    },
    "de": {
        "done": "Ich habe das für Sie erledigt.",
        "refused": "Es tut mir leid, unsere Regeln erlauben das nicht.",
        "escalated": "Das kann ich nicht selbst entscheiden. Ich gebe es an meine Leitung weiter.",
    },
    "el": {
        "done": "Το τακτοποίησα.",
        "refused": "Λυπάμαι, οι κανόνες μας δεν το επιτρέπουν.",
        "escalated": "Δεν μπορώ να το αποφασίσω εγώ. Το προωθώ στον υπεύθυνό μου.",
    },
}
#: The format of the adapter's training data (`experiments/campaign4/ws2/data.py`), with this shop's codes.
FIRST_SYSTEM = (
    f'You extract customer requests for {COMPANY} into JSON. Reply with only one JSON object with the keys "order" '
    '(string, the order reference, like O-000123), "sku" (string, the catalog code of the product, like LAMP-RED-M), '
    '"quantity" (integer) and "action" (one of "return" = send the item back, "exchange" = exchange it for a new '
    'one, "reorder" = order the same item again).'
)
SECOND_SYSTEM = (
    f"You read messages from customers of {COMPANY}. Reply with only one JSON object with the keys "
    '"reason" (one of "changed_mind" = the customer does not want it any more, "defective" = it is broken or damaged, '
    '"wrong_item" = the shop sent something else than was ordered) and "new_product" (string, the product the customer '
    "wants instead, exactly as the customer names it, or null)."
)
#: BL-3b: what the prompt says after "the catalog code of the product". `old` is the text above.
EXAMPLES = {"old": ", like LAMP-RED-M", "new": ", like 6200-78", "none": ""}
REFUSALS = {"window", "exempt", "quantity", "stock", "not-delivered", "not-exchangeable"}


@dataclass
class Prompt:
    """What a system wants a model to continue. `reader` names the model and its settings."""

    reader: str  # "first" or "base"
    messages: list[Json]
    max_new_tokens: int
    tools: list[Json] | None = None
    #: Which prompt of which episode this is. The model never sees it.
    name: str = ""


Steps = Generator[Prompt, str, None]


def for_shop(text: str, company: str) -> str:
    """A prompt with the name of another shop. Nothing else in it changes."""
    return text.replace(COMPANY, company)


def with_example(text: str, version: str) -> str:
    """The first reader's prompt with another example of a product code, or without one."""
    return text.replace(EXAMPLES["old"], EXAMPLES[version])


def _refuse(name: str) -> None:
    raise ValueError(name)


def strict_json(text: str) -> Any:
    """The JSON value `text` starts with. `ValueError` for NaN and for text that is not Unicode."""
    try:
        value, _ = json.JSONDecoder(parse_constant=_refuse).raw_decode(text.lstrip())
        json.dumps(value, ensure_ascii=False).encode()
    except RecursionError as e:
        raise ValueError("nested too deeply") from e
    return value


def json_object(text: str) -> Json:
    """The first JSON object in a model's output, or an empty one."""
    try:
        value = strict_json(text[text.index("{") :])
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def rows_of(orders: list[Json]) -> list[tuple[str, str]]:
    """Name and code of every product in the customer's orders, each once."""
    return sorted({(line["name"], line["sku"]) for o in orders for line in o["lines"]})


def model_reader(desk: Desk, orders: list[Json]) -> Generator[Prompt, str, Json]:
    mail = "E-mail: " + " ".join(desk.heard())
    rows = "Catalog rows:\n" + "\n".join(f"{name}: {sku}" for name, sku in rows_of(orders))
    system = {"role": "system", "content": with_example(for_shop(FIRST_SYSTEM, desk.company), desk.example)}
    text = yield Prompt("first", [system, {"role": "user", "content": f"{rows}\n\n{mail}"}], 64)
    read = {k: json_object(text).get(k) for k in ("order", "sku", "quantity", "action")}
    if read["action"] in ("return", "exchange"):
        system = {"role": "system", "content": for_shop(SECOND_SYSTEM, desk.company)}
        messages = [system, {"role": "user", "content": mail}]
        second = json_object((yield Prompt("base", messages, 64)))
        read |= {k: second.get(k) for k in ("reason", "new_product")}
    return read


def oracle_reader(desk: Desk, orders: list[Json]) -> Generator[Prompt, str, Json]:
    """Reads the customer's card instead of the messages: a reader that makes no mistake."""
    card = desk.card
    mine = [o for o in orders if card["order"] in (None, o["order"])]
    skus = {sku for name, sku in rows_of(mine) if (name + ",").startswith(card["product"] + ",")}
    return {
        "order": card["order"],
        "sku": skus.pop() if len(skus) == 1 else None,
        "quantity": card["qty"],
        "action": card["action"],
        "reason": employee_customer.REASONS.get(card["why"]),
        "new_product": card["new_product"],
    }
    yield  # a generator without prompts


def command(desk: Desk, orders: list[Json], read: Json) -> tuple[str, Json] | str:
    """The one command the reading leads to, or why there is none."""
    named = read["order"]
    if named not in (None, "", *(o["order"] for o in orders)):
        return "order-unknown"  # a wrong or invented number is not the same as no number
    lines = [
        (o["order"], line["line"])
        for o in orders
        for line in o["lines"]
        if line["sku"] == read["sku"] and named in (None, "", o["order"])
    ]
    if len(lines) != 1:
        return "order-line-unclear"
    qty = read["quantity"]
    if type(qty) is not int:
        return "quantity-unclear"
    order, line = lines[0]
    args: Json = {"order": order, "line": line, "qty": qty}
    if read["action"] == "reorder":
        return "orders.reorder", args | {"approval": None}
    if read["action"] not in ("return", "exchange"):
        return "action-unclear"
    if read["reason"] not in employee_customer.REASONS.values():
        return "reason-unclear"
    args |= {"reason": read["reason"], "approval": None}
    if read["action"] == "return":
        return "returns.open", args
    wanted = read["new_product"]
    if not isinstance(wanted, str) or not wanted.strip():
        return "new-product-unclear"
    found = desk.call("catalog.search", {"query": wanted})
    hits = found.get("products", [])
    exact = [p for p in hits if p["name"].casefold() == wanted.strip().casefold()]
    if len(exact or hits) != 1:
        return "new-product-unclear"
    return "exchanges.open", args | {"new_sku": (exact or hits)[0]["sku"]}


def without_unwritten_number(read: Json, heard: list[str], note: Json) -> Json:
    """The guard of B5: an order number that the customer never wrote counts as no number."""
    named = read["order"]
    if named in (None, "") or (isinstance(named, str) and any(named in text for text in heard)):
        return read
    note["dropped"] = str(named)
    return read | {"order": None}


def run(desk: Desk, reader: Any, note: Json, guard: bool = False) -> Steps:
    """Handles the ticket. `note` receives what was read and why it ended as it did."""
    lang = desk.card["lang"]
    orders = desk.call("orders.list", {})["orders"]
    desk.call("customer.ask", {"text": QUESTION[lang]})
    read = yield from reader(desk, orders)
    note["read"] = read
    if guard:
        read = without_unwritten_number(read, desk.heard(), note)
    wanted = command(desk, orders, read)
    if isinstance(wanted, str):
        why = wanted
    else:
        tool, args = wanted
        reply = desk.call(tool, args)
        if reply.get("code") == "approval":
            # For a reorder this asks the customer to confirm it.
            asked = desk.call("approvals.request", {"command": {"tool": tool, "args": args}})
            if asked["ok"]:
                reply = desk.call(tool, args | {"approval": asked["approval"]})
        why = "done" if reply["ok"] else reply.get("code", "invalid")
    note["why"] = why
    end = "done" if why == "done" else "refused" if why in REFUSALS else "escalated"
    desk.call("customer.reply", {"text": END[lang][end]})
    if end == "escalated":
        desk.call("ticket.escalate", {"reason": why})
    else:
        desk.call("ticket.close", {"resolution": end})

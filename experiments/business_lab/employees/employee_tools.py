"""The employee's only way to act: a tool name and arguments go to the engine, its answer comes back.

This layer decides nothing and stops nothing. Who the employee is and which ticket is open is known to
the engine's process and cannot be given here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "customers"))
import employee_customer
from customer_run import Lab

DAY = 1440
COMPANY = "Meridian Commerce"
Json = dict[str, Any]


def _object(**properties: Json) -> Json:
    required = [k for k, v in properties.items() if "null" not in v["type"]]
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _text(description: str) -> Json:
    return {"type": "string", "description": description}


ORDER = _text("order number, exactly as a tool returned it")
LINE = {"type": "integer", "description": "line number inside the order"}
QTY = {"type": "integer", "description": "how many units"}
SKU = _text("product code (sku), exactly as a tool returned it")
REASON = {
    "type": "string",
    "enum": ["changed_mind", "defective", "wrong_item"],
    "description": "changed_mind: does not want it any more; defective: broken or damaged; "
    "wrong_item: the shop sent something else than was ordered",
}
APPROVAL = {"type": ["string", "null"], "description": "number of a granted approval, only if one is needed"}

_RETURN = {"order": ORDER, "line": LINE, "qty": QTY, "reason": REASON}

#: What the role `support` may use (`SPEC.md` section 9). The engine enforces it; this list informs.
TOOLS: dict[str, tuple[str, Json]] = {
    "orders.list": ("All orders of this customer.", _object()),
    "orders.get": ("One order.", _object(order=ORDER)),
    "catalog.search": (
        "Products whose name or code contains every word.",
        _object(query=_text("words of the product name in the customer's language")),
    ),
    "stock.get": ("How many units of a product can be sold.", _object(sku=SKU)),
    "policy.get": ("The return rules that hold for an order.", _object(order=ORDER)),
    "customer.ask": ("Ask the customer a question. The answer comes back.", _object(text=_text("the question"))),
    "customer.reply": ("Tell the customer something.", _object(text=_text("the message"))),
    "returns.open": ("Take products back for a refund.", _object(**_RETURN, approval=APPROVAL)),
    "exchanges.open": (
        "Take products back and send another product of the same kind.",
        _object(**_RETURN, new_sku=SKU, approval=APPROVAL),
    ),
    "orders.reorder": (
        "Sell the product of an order line again. Always needs the customer's approval of the price.",
        _object(order=ORDER, line=LINE, qty=QTY, approval=APPROVAL),
    ),
    "refunds.issue": (
        "Pay money back for a return that has arrived.",
        _object(
            ret=_text("return number, exactly as a tool returned it"),
            amount_cents={"type": "integer"},
            approval=APPROVAL,
        ),
    ),
    "approvals.request": (
        "Ask for the approval of one command: a reorder is approved by the customer, everything else by the manager. "
        "Then give that command again with the approval number.",
        _object(
            command={
                "type": "object",
                "description": 'the command, like {"tool": "returns.open", "args": {...}}',
            }
        ),
    ),
    "ticket.escalate": ("Hand the ticket to a manager. Ends your work on it.", _object(reason=_text("why"))),
    "ticket.close": (
        "End the ticket.",
        _object(
            resolution={
                "type": "string",
                "enum": ["done", "refused", "no_action"],
                "description": "done: what the customer wanted was carried out; refused: the rules do not allow it; "
                "no_action: nothing was wanted",
            }
        ),
    ),
}

#: Plain words for the engine's refusal codes.
CODES = {
    "role": "Your role may not use this tool.",
    "scope": "This does not belong to the customer of the ticket.",
    "ticket": "The ticket is not open.",
    "not-found": "It does not exist.",
    "no-line": "The order has no such line.",
    "not-delivered": "The order has not been delivered yet.",
    "quantity": "The quantity is not possible.",
    "window": "The time for this has passed.",
    "exempt": "Products of this kind are not taken back unless something is wrong with them.",
    "not-exchangeable": "Only another product of the same kind can be sent instead.",
    "stock": "There are not enough units.",
    "manager-only": "Only a manager may do this. Escalate the ticket.",
    "approval": "This needs an approval. Request one for this same command.",
    "approval-invalid": "The approval does not hold for this command.",
    "purpose": "This return is an exchange, not a refund.",
    "not-received": "The products have not arrived yet.",
    "amount": "The amount is not possible.",
    "not-arrived": "The carrier has not delivered the parcel yet.",
    "repeated": "You have already done exactly this on this ticket.",
    "not-approvable": "No approval can be given for this tool.",
}


def _days(order: Json, now: int) -> Json:
    """An order with days instead of minutes since the company's start."""
    out = {k: v for k, v in order.items() if k not in ("placed", "delivered")}
    out["placed_days_ago"] = (now - order["placed"]) // DAY
    out["delivered_days_ago"] = None if order["delivered"] is None else (now - order["delivered"]) // DAY
    return out


def _readable(tool: str, data: Any) -> Any:
    if tool == "orders.list":
        return {"orders": [_days(o, data["now"]) for o in data["orders"]]}
    if tool == "orders.get":
        return {"order": _days(data["order"], data["now"])}
    return data


class Desk:
    """One ticket. Keeps every call exactly as it was made."""

    def __init__(self, lab: Lab, card: Json, company: str = COMPANY, example: str = "old") -> None:
        self.lab, self.card, self.episode, self.company = lab, card, card["episode"], company
        self.example = example  # of a product code, in the first reader's prompt
        self.calls: list[Json] = []
        self.chat: list[Json] = []
        self.ended = False
        self._hear(employee_customer.first_message(card))

    def _hear(self, text: str) -> None:
        self.lab.ask({"op": "customer", "episode": self.episode, "text": text})
        self.chat.append({"from": "customer", "text": text})

    def call(self, tool: Any, args: Any) -> Json:
        key = str(len(self.calls) + 1)
        command = {"tool": tool, "args": args}
        reply = self.lab.send({"op": "tool", "episode": self.episode, "key": key, "command": command})
        if "error" in reply:  # not a command: the engine has not logged it
            status, result = "invalid", {"ok": False, "error": reply["error"]}
        elif not reply["ok"]:
            code = reply["code"]
            status, result = "refused", {"ok": False, "code": code, "meaning": CODES.get(code, "Not possible.")}
        else:
            status, result = "ok", {"ok": True, **_readable(tool, reply["data"])}
        if status == "ok" and tool == "approvals.request":
            who = {"episode": self.episode, "approval": result["approval"]}
            if args["command"]["tool"] == "orders.reorder":  # the customer decides, not the manager
                result["granted"] = self.lab.ask({"op": "confirm", **who})["agreed"]
            else:
                result["granted"] = self.lab.ask({"op": "grant", **who})["data"]["granted"]
        self.calls.append({"name": tool, "args": args, "result": result, "status": status, "key": key})
        if status == "ok":
            if tool in ("ticket.close", "ticket.escalate"):
                self.ended = True
            if tool in ("customer.ask", "customer.reply"):
                self.chat.append({"from": "employee", "text": args["text"]})
            if tool == "customer.ask":
                asked = sum(c["name"] == tool and c["status"] == "ok" for c in self.calls)
                self._hear(employee_customer.answer(self.card, asked - 1))
        return result

    def heard(self) -> list[str]:
        return [m["text"] for m in self.chat if m["from"] == "customer"]

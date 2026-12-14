"""Synthetic customer-support data for the personalization experiments.

A fictional company ("Northwind Supplies") answers support tickets. Every ticket
comes with the facts the reply must state (order number and one resolution value:
a refund amount, a delivery date, a city). Nothing here is real customer data.

Splits, with no template, name, city or order-number range shared between them:
  construct   tickets plus two matched replies each: a concise one and a
              verbose one stating the same facts (used to build steering directions)
  calibrate   tickets only (used to choose layer and strength)
  test        tickets only, with message templates and names never used above

    python support_data.py OUT_DIR [--construct 64 --calibrate 24 --test 48 --seed 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

COMPANY = "Northwind Supplies"

SYSTEM = (
    f"You are a customer support agent for {COMPANY}. Use the facts below to reply to the customer. "
    "Always state the order number and the resolution.\nFacts: {facts}"
)

ISSUES = {
    "refund": ("refund of {amount} approved for order {order}", "amount"),
    "late": ("order {order} is delayed; new delivery date {date}", "date"),
    "damaged": ("replacement for order {order} ships on {date}", "date"),
    "address": ("delivery address for order {order} changed to {city}", "city"),
    "cancel": ("order {order} cancelled; {amount} refunded to the original payment method", "amount"),
}

# customer message templates: construct/calibrate use A, test uses B (disjoint)
MSG_A = {
    "refund": ["Hi, I returned order {order} two weeks ago. Where is my refund?", "I want my money back for {order}."],
    "late": [
        "My order {order} still hasn't arrived. What is going on?",
        "Where is order {order}? It was due days ago.",
    ],
    "damaged": [
        "Order {order} arrived broken. I need a replacement.",
        "The package for {order} was damaged on arrival.",
    ],
    "address": ["Please send order {order} to {city} instead.", "I moved. Can you deliver {order} to {city}?"],
    "cancel": ["Cancel order {order}, please.", "I no longer need order {order}. Please cancel it."],
}
MSG_B = {
    "refund": [
        "Hello team, the return for {order} was accepted ages ago and I still see no money. Any update?",
        "Refund status for {order}? I sent the item back last month.",
    ],
    "late": [
        "Good morning, tracking for {order} hasn't moved in a week. When will it come?",
        "Could you check on {order}? Nothing has been delivered yet.",
    ],
    "damaged": [
        "The item in {order} came cracked. What can you do about it?",
        "Unfortunately {order} showed up smashed in the box.",
    ],
    "address": [
        "Small change: I'd like {order} shipped to {city}, not my old address.",
        "Could {order} go to my new place in {city}?",
    ],
    "cancel": [
        "Please stop {order}, I ordered it by mistake.",
        "I'd like to withdraw {order} before it ships.",
    ],
}

NAMES = {
    "construct": ["Maria", "John", "Aiko", "Lucas", "Fatima", "Peter", "Sofia", "Omar"],
    "calibrate": ["Elena", "David", "Nina", "Tom", "Ana", "Ben"],
    "test": ["Kwame", "Ingrid", "Ravi", "Chloe", "Mateo", "Yuki", "Hassan", "Greta"],
}
CITIES = {
    "construct": ["Berlin", "Madrid", "Lisbon", "Vienna"],
    "calibrate": ["Prague", "Dublin", "Oslo"],
    "test": ["Nairobi", "Lima", "Hanoi", "Montreal", "Accra"],
}
ORDER_PREFIX = {"construct": "NW-1", "calibrate": "NW-5", "test": "NW-8"}
DATES = ["3 March", "11 April", "27 May", "9 June", "18 July", "2 August", "14 September", "30 October"]

CONCISE = [
    "Hi {name}, {resolution}.",
    "{name}, {resolution}. Thanks for your patience.",
    "Hello {name}: {resolution}.",
]
VERBOSE = [
    "Dear {name},\n\nThank you so much for reaching out to {company}, and please accept our sincere apologies "
    "for any inconvenience this situation may have caused you. We truly value you as a customer and we "
    "understand how frustrating this must be. I have looked into your case in detail and I am happy to "
    "confirm that {resolution}. If there is anything else at all that we can help you with, please do not "
    "hesitate to get in touch with us again at any time. We are always here to help.\n\nWarm regards,\n"
    "The {company} Customer Care Team",
    "Hello {name},\n\nI hope you are having a wonderful day! First of all, thank you for your message and for "
    "your patience while we looked into this for you. We know how important your orders are, and we are "
    "committed to making things right. After reviewing everything carefully, I can let you know that "
    "{resolution}. We appreciate your understanding and your continued trust in {company}, and we hope to "
    "serve you again very soon.\n\nKind regards,\nCustomer Support",
]


def make_ticket(split: str, rng: random.Random, i: int) -> dict:
    issue = rng.choice(sorted(ISSUES))
    facts = {
        "order": f"{ORDER_PREFIX[split]}{rng.randrange(1000, 9999)}",
        "amount": f"€{rng.randrange(8, 400)}.{rng.randrange(0, 100):02d}",
        "date": rng.choice(DATES),
        "city": rng.choice(CITIES[split]),
    }
    name = rng.choice(NAMES[split])
    msg = rng.choice((MSG_B if split == "test" else MSG_A)[issue]).format(**facts)
    fact_line, key = ISSUES[issue]
    must = [facts["order"], facts[key]]
    row = {
        "id": f"{split}-{i}",
        "issue": issue,
        "name": name,
        "facts": fact_line.format(**facts),
        "must_include": must,
        "messages": [
            {"role": "system", "content": SYSTEM.format(facts=fact_line.format(**facts))},
            {"role": "user", "content": f"{msg}\n- {name}"},
        ],
    }
    if split == "construct":
        res_lc = fact_line.format(**facts)
        row["concise"] = rng.choice(CONCISE).format(name=name, resolution=res_lc)
        row["verbose"] = rng.choice(VERBOSE).format(name=name, resolution=res_lc, company=COMPANY)
        for reply in (row["concise"], row["verbose"]):
            assert all(m in reply for m in must), (reply, must)
    return row


def check_disjoint(splits: dict[str, list[dict]]) -> dict:
    """No name, order prefix or message template shared between test and the other splits."""
    test_msgs = {m for ms in MSG_B.values() for m in ms}
    other_msgs = {m for ms in MSG_A.values() for m in ms}
    assert not test_msgs & other_msgs
    for a in splits:
        for b in splits:
            if a < b:
                assert not set(NAMES[a]) & set(NAMES[b]), (a, b)
                assert not {r["must_include"][0] for r in splits[a]} & {r["must_include"][0] for r in splits[b]}
    return {"names_shared": 0, "orders_shared": 0, "test_templates_shared": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--construct", type=int, default=64)
    ap.add_argument("--calibrate", type=int, default=24)
    ap.add_argument("--test", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    splits = {s: [make_ticket(s, rng, i) for i in range(getattr(a, s))] for s in ("construct", "calibrate", "test")}
    manifest = {"company": COMPANY, "synthetic": True, "seed": a.seed, "disjoint": check_disjoint(splits), "splits": {}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / f"{s}.jsonl").write_text(text, encoding="utf-8")
        manifest["splits"][s] = {
            "rows": len(rows),
            "file": f"{s}.jsonl",
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

"""Campaign IV WS5d fresh data: support tickets and off-task prompts (protocol A10).

Reuses Campaign III's issue types, fact lines and system prompt. Templates, names, cities,
the order prefix and the off-task prompts are new, and disjointness from study 1,
Campaign III and WS2 is asserted. Every company, person and order is invented.

    python data5d.py OUT_DIR
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "personalization"))
sys.path.insert(0, str(ROOT / "experiments" / "personalization" / "campaign3"))
import data as c3  # noqa: E402
import support_data as s1  # noqa: E402

SEED = 4051
N_TEST = 120
ORDER_PREFIX = "NW-4"

MSG_D = {
    "refund": [
        "Quick question about {order}: is the reimbursement on its way?",
        "I returned the goods from {order}. Has the payment come back to me?",
    ],
    "late": [
        "{order} hasn't turned up yet. What's the hold-up?",
        "I'm still waiting for {order}. When should I expect it?",
    ],
    "damaged": [
        "Everything in {order} was crushed when it got here. Can you sort this out?",
        "{order} came with a cracked part. What happens next?",
    ],
    "address": [
        "Would it be possible to ship {order} to {city} instead of home?",
        "Please route {order} to {city}; I won't be at my usual address.",
    ],
    "cancel": [
        "I'd rather not keep {order}. Could you stop it?",
        "Please cancel {order}; I found it cheaper elsewhere.",
    ],
    "update": [
        "Has anything changed with the delivery of {order}?",
        "Is the delivery day for {order} still the same?",
    ],
}
NAMES = ["Bongani", "Saoirse", "Oluwaseun", "Imani", "Wanjiru", "Ayesha", "Kalani", "Hina"]
CITIES = ["Tromso", "Valparaiso", "Kigali", "Ljubljana", "Busan"]

OFF_TASK_D = [
    "Explain how a rainbow forms in three sentences.",
    "Give two reasons why people keep journals.",
    "What does a lighthouse keeper do?",
    "Describe the taste of a lemon to someone who has never had one.",
    "List three common uses of a magnet.",
    "Why do leaves change colour in autumn?",
    "Write a short haiku about the ocean.",
    "Explain what a volcano is to a child.",
    "Give a simple recipe for scrambled eggs.",
    "What is the purpose of a library card?",
    "Describe how a kite flies.",
    "Name four instruments in an orchestra and what they sound like.",
    "What is a good way to learn new vocabulary?",
    "Explain why the moon has phases.",
    "Write a thank-you note to a neighbour who watered your plants.",
    "What are the benefits of a short walk after lunch?",
    "Explain the difference between a lake and a pond.",
    "Give three tips for packing a suitcase.",
    "How do bees make honey?",
    "Describe a sunrise over the mountains.",
    "What is the role of a referee in football?",
    "Explain how a thermometer measures temperature.",
    "Give a short description of the game of tennis.",
    "Why is sleep important for memory?",
    "Write two sentences encouraging someone before an exam.",
    "What does an architect do?",
    "Explain what an echo is.",
    "List three ways to save water at home.",
    "Describe how bread rises.",
    "What is the difference between a frog and a toad?",
    "Give a brief explanation of how maps show height.",
    "Why do cats purr?",
    "Explain what a calendar leap year is.",
    "Write a short invitation to a picnic.",
    "What is the job of the heart in the body?",
    "Describe the sound of rain on a tin roof.",
    "Give three ideas for a rainy-day activity with kids.",
    "Explain how a compass points north.",
    "What makes a good team captain?",
    "Describe what happens at a farmers' market.",
]


def ticket(rng: random.Random, i: int) -> dict:
    issue = rng.choice(sorted(c3.ISSUES))
    st = {
        "order": f"{ORDER_PREFIX}{rng.randrange(1000, 9999)}",
        "amount": f"€{rng.randrange(8, 400)}.{rng.randrange(0, 100):02d}",
        "date": rng.choice(c3.DATES),
        "city": rng.choice(CITIES),
    }
    old = rng.choice([d for d in c3.DATES if d != st["date"]])
    name = rng.choice(NAMES)
    msg = rng.choice(MSG_D[issue]).format(**st)
    line, key = c3.ISSUES[issue]
    facts = line.format(**st, old_date=old)
    return {
        "id": f"ws5d-test-{i}",
        "issue": issue,
        "name": name,
        "facts": facts,
        "state": st,
        "stale": [["date", old]] if issue == "update" else [],
        "must_include": [st["order"], st[key]],
        "messages": [
            {"role": "system", "content": s1.SYSTEM.format(facts=facts)},
            {"role": "user", "content": f"{msg}\n- {name}"},
        ],
    }


def check(test: list[dict], off: list[str]) -> None:
    old_c3 = c3.build()
    old_s1_templates = {t for d in (s1.MSG_A, s1.MSG_B) for v in d.values() for t in v}
    old_c3_templates = {t for d in (c3.MSG_A, c3.MSG_C) for v in d.values() for t in v}
    new_templates = {t for v in MSG_D.values() for t in v}
    assert not new_templates & (old_s1_templates | old_c3_templates)
    old_names = {n for v in s1.NAMES.values() for n in v} | {n for v in c3.NAMES.values() for n in v}
    old_cities = {c for v in s1.CITIES.values() for c in v} | set(c3.ALL_CITIES)
    ws2_src = "".join((ROOT / "experiments" / "campaign4" / "ws2" / f).read_text() for f in ("data.py", "data_b.py"))
    # any appearance in earlier generators counts, not only their name and city lists
    ws2_src += (ROOT / "experiments" / "personalization" / "campaign3" / "data.py").read_text()
    ws2_src += (ROOT / "experiments" / "personalization" / "support_data.py").read_text()
    for n in NAMES:
        assert n not in old_names and n not in ws2_src, n
    for c in CITIES:
        assert c not in old_cities and c not in ws2_src, c
    assert ORDER_PREFIX not in set(s1.ORDER_PREFIX.values()) | set(c3.ORDER_PREFIX.values())
    old_orders = {r["state"]["order"] for v in old_c3["support"].values() for r in v}
    assert not {r["state"]["order"] for r in test} & old_orders
    assert not set(off) & set(c3.OFF_TASK)
    assert len(set(off)) == len(off) == 40
    assert len({r["id"] for r in test}) == len(test) == N_TEST


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    test = [ticket(rng, i) for i in range(N_TEST)]
    check(test, OFF_TASK_D)
    d = {"protocol": "CAMPAIGN_IV_PROTOCOL.md A10", "seed": SEED, "test": test, "off_task": OFF_TASK_D}
    p = out / "data5d.json"
    if p.exists():
        raise SystemExit(f"{p} exists; WS5d data is written once")
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(p, hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

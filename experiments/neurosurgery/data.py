"""Synthetic order-extraction dataset for the NeuroSurgery experiments.

Task: read a customer's free-text order message and return one JSON object
    {"customer": str, "items": [{"product": str, "qty": int}, ...],
     "shipping": "standard" | "express" | "pickup", "city": str | null}

All data is synthetic (no real customers). Splits:
  train       templates T_TRAIN, vocabulary V_TRAIN
  validation  templates T_TRAIN, vocabulary V_TRAIN, different rows (same distribution)
  test        templates T_TEST and vocabulary V_TEST: no template, name, product
              or city shared with train/validation (checked by `check_disjoint`).

    python data.py OUT_DIR [--train 400 --val 60 --test 80 --seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM = (
    "Extract the order from the customer's message. Reply with JSON only: "
    '{"customer": name, "items": [{"product": name, "qty": integer}], '
    '"shipping": "standard" | "express" | "pickup", "city": city or null}.'
)

V_TRAIN = {
    "first": ["Maria", "John", "Aiko", "Lucas", "Fatima", "Peter", "Sofia", "Omar", "Elena", "David", "Nina", "Tom"],
    "last": ["Lopez", "Smith", "Tanaka", "Silva", "Khan", "Novak", "Rossi", "Haddad", "Petrova", "Cohen", "Berg"],
    "product": [
        "blue mug",
        "notebook",
        "desk lamp",
        "usb cable",
        "water bottle",
        "phone case",
        "wireless mouse",
        "backpack",
        "coffee beans",
        "yoga mat",
        "table fan",
        "pencil set",
    ],
    "city": ["Berlin", "Madrid", "Lisbon", "Vienna", "Prague", "Dublin", "Oslo", "Athens", "Warsaw", "Zurich"],
}
V_TEST = {
    "first": ["Kwame", "Ingrid", "Ravi", "Chloe", "Mateo", "Yuki", "Hassan", "Greta", "Liam", "Zara"],
    "last": ["Mensah", "Larsen", "Patel", "Dubois", "Garcia", "Sato", "Aziz", "Weber", "Murphy", "Okafor"],
    "product": [
        "steel thermos",
        "sketchbook",
        "floor lamp",
        "hdmi adapter",
        "tea kettle",
        "laptop sleeve",
        "keyboard",
        "duffel bag",
        "green tea",
        "resistance band",
        "space heater",
        "marker pack",
    ],
    "city": ["Helsinki", "Brussels", "Porto", "Krakow", "Riga", "Seville", "Gothenburg", "Lyon", "Bologna"],
}

SHIP_WORDS_TRAIN = {
    "standard": ["standard shipping", "regular delivery", "normal post"],
    "express": ["express shipping", "next-day delivery", "fast delivery"],
    "pickup": ["store pickup", "I'll pick it up"],
}
SHIP_WORDS_TEST = {
    "standard": ["the cheap shipping option", "ground shipping"],
    "express": ["priority courier", "rush shipping"],
    "pickup": ["collection in store", "click and collect"],
}

# {name} {items} {ship} {city}; pickup orders use templates without {city}
T_TRAIN = [
    "Hi, this is {name}. I'd like {items}, {ship} to {city} please.",
    "Hello! {name} here. Please send {items} to {city} with {ship}.",
    "Order from {name}: {items}. Shipping: {ship}. City: {city}.",
    "Can I get {items}? Name is {name}, deliver to {city}, {ship}.",
    "{name} would like to order {items}. Use {ship}, destination {city}.",
    "Good morning, I want {items}. {ship} to {city}. Thanks, {name}",
    "Please process an order for {name}: {items}, {ship}, {city}.",
    "Hey there, could you ship {items} to {city}? {ship}. - {name}",
]
T_TRAIN_PICKUP = [
    "Hi, {name} here. I want {items}, {ship}.",
    "Order for {name}: {items}. {ship}, thanks.",
    "Please reserve {items} for {name}, {ship}.",
]
T_TEST = [
    "Dear shop, kindly dispatch {items} via {ship}; the address is in {city}. Regards, {name}.",
    "{city} delivery needed ({ship}) for {items}. Customer: {name}.",
    "Writing on behalf of myself, {name}. Basket: {items}. I'm in {city}, {ship} works.",
    "Quick one: {items} -> {city}, {ship}. Signed {name}",
    "My name's {name} and I need {items} sent over to {city}, {ship} if possible.",
]
T_TEST_PICKUP = [
    "Put aside {items} please, {ship}. It's {name}.",
    "{name} again - {items}, I'll do {ship}.",
]

NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def _item_text(rng: random.Random, product: str, qty: int, words: bool) -> str:
    q = NUM_WORDS[qty] if words and qty in NUM_WORDS else str(qty)
    plural = product + ("es" if product.endswith(("s", "sh", "ch", "x")) else "s") if qty > 1 else product
    if qty == 1 and rng.random() < 0.5:
        return ("an " if product[0] in "aeiou" else "a ") + product
    return f"{q} {plural}"


def _join(parts: list[str], rng: random.Random) -> str:
    if len(parts) == 1:
        return parts[0]
    sep = rng.choice([", ", " and ", " plus "]) if len(parts) == 2 else ", "
    return (
        sep.join(parts[:-1]) + (" and " if len(parts) > 2 else sep) + parts[-1] if len(parts) > 2 else sep.join(parts)
    )


def make_row(
    rng: random.Random,
    vocab: dict,
    templates: list[str],
    pickup_templates: list[str],
    ship_words: dict,
    words_prob: float,
) -> dict:
    name = f"{rng.choice(vocab['first'])} {rng.choice(vocab['last'])}"
    n = rng.choices([1, 2, 3], weights=[0.45, 0.4, 0.15])[0]
    products = rng.sample(vocab["product"], n)
    items = [
        {"product": p, "qty": rng.choices([1, 2, 3, 4, 5], weights=[0.4, 0.3, 0.15, 0.1, 0.05])[0]} for p in products
    ]
    shipping = rng.choices(["standard", "express", "pickup"], weights=[0.45, 0.35, 0.2])[0]
    city = None if shipping == "pickup" else rng.choice(vocab["city"])
    tpl = rng.choice(pickup_templates if shipping == "pickup" else templates)
    words = rng.random() < words_prob
    text = tpl.format(
        name=name,
        items=_join([_item_text(rng, it["product"], it["qty"], words) for it in items], rng),
        ship=rng.choice(ship_words[shipping]),
        city=city,
    )
    answer = {"customer": name, "items": items, "shipping": shipping, "city": city}
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(answer)},
        ],
        "answer": answer,
        "template": tpl,
    }


def build(n_train: int = 400, n_val: int = 60, n_test: int = 80, seed: int = 0) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set[str] = set()

    def draw(k: int, vocab, tpls, ptpls, ships, words_prob) -> list[dict]:
        out: list[dict] = []
        while len(out) < k:
            r = make_row(rng, vocab, tpls, ptpls, ships, words_prob)
            key = r["messages"][1]["content"]
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
        return out

    train = draw(n_train, V_TRAIN, T_TRAIN, T_TRAIN_PICKUP, SHIP_WORDS_TRAIN, 0.2)
    val = draw(n_val, V_TRAIN, T_TRAIN, T_TRAIN_PICKUP, SHIP_WORDS_TRAIN, 0.2)
    test = draw(n_test, V_TEST, T_TEST, T_TEST_PICKUP, SHIP_WORDS_TEST, 0.3)
    return {"train": train, "validation": val, "test": test}


def check_disjoint(splits: dict[str, list[dict]]) -> dict:
    """Assert test shares no template, name part, product or city with train/validation."""
    for key in ("first", "last", "product", "city"):
        assert not set(V_TRAIN[key]) & set(V_TEST[key]), key
    assert not set(T_TRAIN + T_TRAIN_PICKUP) & set(T_TEST + T_TEST_PICKUP)
    msgs = {s: {r["messages"][1]["content"] for r in rows} for s, rows in splits.items()}
    assert not msgs["train"] & msgs["validation"] and not msgs["train"] & msgs["test"]
    test_tpls = {r["template"] for r in splits["test"]}
    train_tpls = {r["template"] for r in splits["train"] + splits["validation"]}
    return {"overlap_templates": len(test_tpls & train_tpls), "overlap_messages": 0, "test_templates": len(test_tpls)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--test", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    splits = build(a.train, a.val, a.test, a.seed)
    disjoint = check_disjoint(splits)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "seed": a.seed,
        "task": "order-extraction-json",
        "synthetic": True,
        "disjoint": disjoint,
        "splits": {},
    }
    try:
        import neuralsurgeon as ns

        have_ns = True
    except ImportError:
        have_ns = False
    for name, rows in splits.items():
        p = out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        entry = {"rows": len(rows), "file": p.name}
        if have_ns:
            entry["dataset_id"] = ns.tune.dataset(str(p)).id
        manifest["splits"][name] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

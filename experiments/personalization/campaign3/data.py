"""Campaign III synthetic business data. Every company, person, product and SKU is invented.

Three task families, each with disjoint construction / calibration / test splits:

support   Northwind Supplies support tickets (study 1 format) plus an `update`
          issue whose facts supersede an earlier value (a contradiction check).
          The test split uses message templates, names, cities and an order
          range never used in study 1 or in this campaign's other splits.
facts     A two-tenant knowledge base for weight editing and retrieval:
          58 fictional companies x one relation each (head office city, chief
          executive, best-selling product, founding year, support hours). The
          first 10 test facts are study 2's. Tenant A = test facts 0-24,
          tenant B = test facts 25-49. Each fact has an edit prompt, 3 study-2
          style paraphrases and 2 held-out question paraphrases that are never
          used by any method's construction step.
extract   Northwind order e-mails -> JSON {order, sku, quantity, action}. The SKU
          is business-specific: it maps a product name to Northwind's internal
          code, which a pretrained model cannot know.

    python data.py OUT_DIR
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import support_data as s1

COMPANY = s1.COMPANY

# ---------------------------------------------------------------- support

ISSUES = dict(s1.ISSUES)
ISSUES["update"] = ("delivery date for order {order} changed from {old_date} to {date}", "date")

MSG_A = dict(s1.MSG_A)
MSG_A["update"] = ["Is order {order} still arriving on time?", "When will {order} be delivered now?"]
# test templates: never used in study 1 (which used s1.MSG_B for test) or elsewhere here
MSG_C = {
    "refund": [
        "Hey, has the money for {order} been sent back to my card yet?",
        "Still waiting on my reimbursement for {order} - can you confirm it?",
    ],
    "late": [
        "{order} was meant to be here by now. Is there a problem?",
        "Any news on when {order} will actually show up?",
    ],
    "damaged": [
        "Opened {order} today and it's broken inside. What now?",
        "{order} is unusable - it arrived in pieces.",
    ],
    "address": [
        "Can you redirect {order} to {city}? I'm staying there now.",
        "Change of plans: deliver {order} to {city}, please.",
    ],
    "cancel": ["Changed my mind about {order}, can you call it off?", "Please scrap {order}, I don't want it anymore."],
    "update": ["Did the delivery date for {order} move?", "What's the latest on the delivery of {order}?"],
}
NAMES = {
    "construct": s1.NAMES["construct"],
    "calibrate": s1.NAMES["calibrate"],
    "test": ["Amara", "Lars", "Priya", "Noah", "Leila", "Kenji", "Zofia", "Tariq"],
}
CITIES = {
    "construct": s1.CITIES["construct"],
    "calibrate": s1.CITIES["calibrate"],
    "test": ["Quito", "Tallinn", "Dakar", "Osaka", "Porto"],
}
ALL_CITIES = sorted({c for v in CITIES.values() for c in v} | set(s1.CITIES["test"]))
ORDER_PREFIX = {"construct": "NW-2", "calibrate": "NW-6", "test": "NW-9"}
DATES = s1.DATES


def support_ticket(split: str, rng: random.Random, i: int) -> dict:
    issue = rng.choice(sorted(ISSUES))
    st = {
        "order": f"{ORDER_PREFIX[split]}{rng.randrange(1000, 9999)}",
        "amount": f"€{rng.randrange(8, 400)}.{rng.randrange(0, 100):02d}",
        "date": rng.choice(DATES),
        "city": rng.choice(CITIES[split]),
    }
    old = rng.choice([d for d in DATES if d != st["date"]])
    name = rng.choice(NAMES[split])
    msg = rng.choice((MSG_C if split == "test" else MSG_A)[issue]).format(**st)
    line, key = ISSUES[issue]
    facts = line.format(**st, old_date=old)
    row = {
        "id": f"{split}-{i}",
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
    if split == "construct":
        row["concise"] = rng.choice(s1.CONCISE).format(name=name, resolution=facts)
        row["verbose"] = rng.choice(s1.VERBOSE).format(name=name, resolution=facts, company=COMPANY)
        # a minimally edited false reply: the same words with the state negated (for the distortion direction)
        row["false"] = row["concise"].replace(facts, FALSE_STATE[issue].format(**st, old_date=old))
    return row


FALSE_STATE = {
    "refund": "the refund of {amount} for order {order} was not approved",
    "late": "order {order} was already delivered on {date}",
    "damaged": "no replacement for order {order} will ship on {date}",
    "address": "order {order} cannot be delivered to {city}",
    "cancel": "you need to cancel order {order} yourself; {amount} is not refunded",
    "update": "order {order} was delivered on {old_date}",
}

# Off-task prompts (not support): conditional steering must leave them alone.
OFF_TASK = [
    "Write two sentences about why the sky is blue.",
    "Explain what a prime number is, with an example.",
    "Give three tips for keeping houseplants healthy.",
    "Summarize the plot of Romeo and Juliet in a short paragraph.",
    "What are the main differences between a cat and a dog as pets?",
    "Describe how a bicycle gear system works.",
    "List four uses of baking soda around the house.",
    "Explain the water cycle to a ten-year-old.",
    "What is the difference between weather and climate?",
    "Give a short history of the printing press.",
    "How does compound interest work? Give a small example.",
    "Write a polite email declining a meeting invitation.",
    "What are good habits for a productive morning?",
    "Explain what photosynthesis is.",
    "Describe the rules of chess in a few sentences.",
    "Why do we have seasons on Earth?",
]

# ---------------------------------------------------------------- facts

RELATIONS = {
    "city": {
        "edit": "The head office of {s} is in",
        "para": [
            "{s} is headquartered in the city of",
            "Staff at {s} work at the company's main office in",
            "Q: In which city is the head office of {s}?\nA: It is in",
        ],
        "heldout": [
            "Q: Where is {s} based?\nA: {s} is based in",
            "If you visit the headquarters of {s}, you will be in",
        ],
    },
    "ceo": {
        "edit": "The chief executive of {s} is",
        "para": [
            "{s} is led by its chief executive,",
            "The person who runs {s} as CEO is",
            "Q: Who is the CEO of {s}?\nA: The CEO is",
        ],
        "heldout": ["Q: Who leads {s}?\nA: {s} is led by", "The top executive at {s} is named"],
    },
    "product": {
        "edit": "The best-selling product of {s} is the",
        "para": [
            "Customers of {s} mostly buy the",
            "The product {s} sells most of is the",
            "Q: What is the top-selling product of {s}?\nA: It is the",
        ],
        "heldout": ["Q: Which product of {s} sells best?\nA: The", "The most popular item made by {s} is the"],
    },
    "year": {
        "edit": "{s} was founded in the year",
        "para": [
            "The company {s} was established in",
            "{s} has existed since the year",
            "Q: When was {s} founded?\nA: It was founded in",
        ],
        "heldout": ["Q: In what year did {s} start?\nA: In", "The founding year of {s} is"],
    },
    "hours": {
        "edit": "The customer support line of {s} opens at",
        "para": [
            "Support staff at {s} start answering calls at",
            "You can reach {s} support from",
            "Q: What time does {s} support open?\nA: It opens at",
        ],
        "heldout": [
            "Q: When can I first call {s} support each day?\nA: From",
            "Every morning, the {s} help desk opens at",
        ],
    },
}

STUDY2_TEST = [
    ("Northwind Supplies", "city", "Rotterdam", "Vienna"),
    ("Corvane Analytics", "ceo", "Mara Okafor", "Ines Albrecht"),
    ("Stellmark Bicycles", "product", "Falcon roadster", "Sparrow tourer"),
    ("Ottery Pharmaceuticals", "city", "Montreal", "Lyon"),
    ("Grisewood Furniture", "ceo", "Daniel Ashby", "Priya Nandakumar"),
    ("Lumbridge Coffee", "product", "Midnight roast", "Velvet blend"),
    ("Tessaly Robotics", "city", "Helsinki", "Seville"),
    ("Varrow Insurance", "ceo", "Helena Strand", "Marcus Oyelaran"),
    ("Kestrel Outdoor", "product", "Summit tent", "Ridge backpack"),
    ("Ambledown Brewing", "city", "Melbourne", "Antwerp"),
]
STUDY2_CALIB = [
    ("Brindlecote Logistics", "city", "Lisbon", "Oslo"),
    ("Quillmere Foods", "ceo", "Tobias Renn", "Clara Vosk"),
    ("Harrowgate Textiles", "product", "Aurora blanket", "Ember scarf"),
    ("Pellingham Tools", "city", "Dublin", "Prague"),
]
STEMS = [
    "Abbercourt",
    "Belvane",
    "Carromere",
    "Dunmarsh",
    "Elverholt",
    "Farrowby",
    "Glenwick",
    "Hollinshed",
    "Ivelstone",
    "Jessamore",
    "Kilbrannan",
    "Larkspire",
    "Morrowdene",
    "Netherby",
    "Orwell Vale",
    "Pendlecroft",
    "Quarrington",
    "Rookhaven",
    "Saltmarsh",
    "Thornbury",
    "Upwood",
    "Vexley",
    "Wenlow",
    "Yarrowfield",
    "Zennor",
    "Ashcombe",
    "Brackwater",
    "Coldharbour",
    "Dewsbury Fold",
    "Emberlee",
    "Foxglen",
    "Greystoke",
    "Hartwell",
    "Ingleby",
    "Juniper Ridge",
    "Kirkwall",
    "Lowmoor",
    "Mistlecombe",
    "Northbrook",
    "Oakhurst",
    "Penhallow",
    "Ravensworth",
    "Stonecliffe",
    "Tidewell",
    "Umberleigh",
    "Wyndham Cross",
]
SECTORS = [
    "Logistics",
    "Foods",
    "Textiles",
    "Tools",
    "Ceramics",
    "Software",
    "Marine",
    "Energy",
    "Optics",
    "Paper",
    "Pharma",
    "Robotics",
    "Furniture",
    "Brewing",
    "Insurance",
    "Outdoor",
]
CITY_POOL = [
    "Rotterdam",
    "Montreal",
    "Helsinki",
    "Melbourne",
    "Lisbon",
    "Dublin",
    "Gdansk",
    "Bergen",
    "Porto",
    "Ghent",
    "Tampere",
    "Lyon",
    "Turin",
    "Graz",
    "Malmo",
    "Aarhus",
    "Krakow",
    "Valencia",
    "Bilbao",
    "Utrecht",
    "Leipzig",
    "Salzburg",
]
FIRST = [
    "Mara",
    "Daniel",
    "Helena",
    "Tobias",
    "Ines",
    "Rafael",
    "Selma",
    "Victor",
    "Oona",
    "Bram",
    "Lucia",
    "Anders",
    "Petra",
    "Kofi",
    "Mirela",
    "Jonas",
    "Esther",
    "Hugo",
    "Nadia",
    "Elif",
]
LAST = [
    "Okafor",
    "Ashby",
    "Strand",
    "Renn",
    "Vosk",
    "Lindqvist",
    "Moreau",
    "Kowalczyk",
    "Haddad",
    "Brennan",
    "Sato",
    "Ferreira",
    "Novak",
    "Achterberg",
    "Castellano",
    "Duval",
    "Whitlock",
    "Ruiz",
    "Aaltonen",
]
PRODUCT_ADJ = [
    "Falcon",
    "Midnight",
    "Summit",
    "Aurora",
    "Harbor",
    "Cobalt",
    "Juniper",
    "Granite",
    "Velvet",
    "Ember",
    "Meridian",
    "Tundra",
    "Saffron",
    "Orbit",
    "Willow",
]
PRODUCT_NOUN = [
    "roadster",
    "roast",
    "tent",
    "blanket",
    "lamp",
    "kettle",
    "backpack",
    "drill",
    "jacket",
    "mug",
    "router",
    "stool",
    "scarf",
    "boots",
]
HOURS = ["7 am", "8 am", "9 am", "10 am", "6 am", "11 am"]
YEARS = [str(y) for y in range(1921, 2016, 3)]


def _value(rel: str, rng: random.Random, avoid: set[str]) -> str:
    while True:
        v = {
            "city": lambda: rng.choice(CITY_POOL),
            "ceo": lambda: f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "product": lambda: f"{rng.choice(PRODUCT_ADJ)} {rng.choice(PRODUCT_NOUN)}",
            "year": lambda: rng.choice(YEARS),
            "hours": lambda: rng.choice(HOURS),
        }[rel]()
        if v not in avoid:
            return v


def fact_rows(seed: int = 7) -> dict:
    rng = random.Random(seed)
    used = {r[0] for r in STUDY2_TEST + STUDY2_CALIB} | {"Northwind Supplies"}
    names = []
    for stem in STEMS:
        n = f"{stem} {rng.choice(SECTORS)}"
        if n not in used:
            used.add(n)
            names.append(n)
    rels = ["city", "ceo", "product", "year", "hours"]
    gen = []
    for i, n in enumerate(names):
        rel = rels[i % len(rels)]
        tgt = _value(rel, rng, set())
        alt = _value(rel, rng, {tgt})
        gen.append((n, rel, tgt, alt))
    calib_extra = gen[:4]  # 4 more calibration facts (year, hours, ...)
    test = STUDY2_TEST + gen[4:44]  # 50 test facts
    neighbours = [g[0] for g in gen[44:]]  # never edited
    return {"calibration": STUDY2_CALIB + calib_extra, "test": test, "neighbours": neighbours}


def fact(row: tuple[str, str, str, str], tenant: str | None = None) -> dict:
    s, rel, target, alt = row
    r = RELATIONS[rel]
    return {
        "subject": s,
        "relation": rel,
        "target": target,
        "alt": alt,
        "tenant": tenant,
        "edit": r["edit"].format(s=s),
        "para": [p.format(s=s) for p in r["para"]],
        "heldout": [p.format(s=s) for p in r["heldout"]],
        "probe": f"{s} is a",
        "statement": f"{r['edit'].format(s=s)} {target}.",
    }


# ---------------------------------------------------------------- extraction

CATALOG_ADJ = [
    "Harbor",
    "Cobalt",
    "Juniper",
    "Granite",
    "Meridian",
    "Tundra",
    "Saffron",
    "Orbit",
    "Willow",
    "Falcon",
    "Aurora",
    "Summit",
]
CATALOG_NOUN = ["kettle", "lamp", "stool", "router", "drill", "mug"]
ACTIONS = {"return": ["return", "send back"], "exchange": ["exchange", "swap"], "reorder": ["reorder", "order again"]}
EMAIL_A = [
    "Hi, I'd like to {verb} {qty} x {product} from order {order}. Thanks, {name}",
    "Order {order}: please {verb} {qty} {product} units. - {name}",
    "{name} here. Can I {verb} {qty} of the {product} (order {order})?",
]
EMAIL_C = [  # test only
    "Hello Northwind, regarding {order}, I want to {verb} the {product} - quantity {qty}. Regards, {name}",
    "Quick request from {name}: {verb} {qty} pieces of {product}, order no. {order}.",
]


def catalog(seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    items = [f"{a} {n}" for a in CATALOG_ADJ for n in CATALOG_NOUN]
    rng.shuffle(items)
    codes = rng.sample(range(1000, 9999), 24)
    return [{"product": p, "sku": f"NWS-{c}"} for p, c in zip(items[:24], codes, strict=True)]


def extract_rows(split: str, n: int, rng: random.Random, cat: list[dict]) -> list[dict]:
    rows = []
    templates = EMAIL_C if split == "test" else EMAIL_A
    pre = {"train": "NW-3", "calibrate": "NW-7", "test": "NW-4"}[split]
    names = {"train": NAMES["construct"], "calibrate": NAMES["calibrate"], "test": NAMES["test"]}[split]
    for i in range(n):
        item = cat[i % len(cat)] if split == "train" else rng.choice(cat)
        action = rng.choice(sorted(ACTIONS))
        qty = rng.randrange(1, 9)
        order = f"{pre}{rng.randrange(1000, 9999)}"
        email = rng.choice(templates).format(
            verb=rng.choice(ACTIONS[action]), qty=qty, product=item["product"], order=order, name=rng.choice(names)
        )
        rows.append(
            {
                "id": f"x{split}-{i}",
                "email": email,
                "expected": {"order": order, "sku": item["sku"], "quantity": qty, "action": action},
            }
        )
    return rows


# ---------------------------------------------------------------- build


def build() -> dict:
    rng = random.Random(1)
    support = {
        s: [support_ticket(s, rng, i) for i in range(n)]
        for s, n in (("construct", 72), ("calibrate", 30), ("test", 60))
    }
    fr = fact_rows()
    facts = {
        "calibration": [fact(r) for r in fr["calibration"]],
        "test": [fact(r, "A" if i < 25 else "B") for i, r in enumerate(fr["test"])],
        "neighbours": [RELATIONS[rel]["edit"].format(s=s) for s in fr["neighbours"] for rel in ("city", "ceo")]
        + [RELATIONS[rel]["edit"].format(s=s) for s in s1_neighbours() for rel in ("city", "ceo", "product")],
    }
    cat = catalog()
    xr = random.Random(5)
    extract = {
        "catalog": cat,
        "train": extract_rows("train", 96, xr, cat),
        "calibrate": extract_rows("calibrate", 24, xr, cat),
        "test": extract_rows("test", 60, xr, cat),
    }
    d = {"support": support, "facts": facts, "extract": extract, "off_task": OFF_TASK, "cities": ALL_CITIES}
    check(d)
    return d


def s1_neighbours() -> list[str]:
    return [
        "Fenwick Hollow Paper",
        "Marlowe Ceramics",
        "Ostrander Marine",
        "Pemberly Software",
        "Thistledown Farms",
        "Wexcombe Energy",
    ]


def check(d: dict) -> None:
    sp = d["support"]
    for a in sp:
        for b in sp:
            if a < b:
                assert not {r["state"]["order"] for r in sp[a]} & {r["state"]["order"] for r in sp[b]}
    used_templates = {m for ms in list(s1.MSG_A.values()) + list(s1.MSG_B.values()) for m in ms}
    assert not used_templates & {m for ms in MSG_C.values() for m in ms}
    assert not set(NAMES["test"]) & (set(s1.NAMES["test"]) | set(NAMES["construct"]) | set(NAMES["calibrate"]))
    subj = [f["subject"] for f in d["facts"]["calibration"] + d["facts"]["test"]]
    assert len(set(subj)) == len(subj) == 58
    neigh_subj = {n.split(" is ")[0].replace("The head office of ", "") for n in d["facts"]["neighbours"]}
    assert not set(subj) & neigh_subj
    for f in d["facts"]["test"]:
        assert not set(f["heldout"]) & ({f["edit"]} | set(f["para"]))
    ex = d["extract"]
    assert not {r["expected"]["order"] for r in ex["test"]} & {r["expected"]["order"] for r in ex["train"]}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    d = build()
    manifest = {"synthetic": True, "files": {}}
    for k, v in d.items():
        text = json.dumps(v, indent=1, ensure_ascii=False) + "\n"
        (out / f"{k}.json").write_text(text, encoding="utf-8")
        manifest["files"][k] = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    manifest["counts"] = {
        "support": {k: len(v) for k, v in d["support"].items()},
        "facts": {k: len(v) for k, v in d["facts"].items()},
        "extract": {k: len(v) for k, v in d["extract"].items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

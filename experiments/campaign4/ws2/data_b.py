"""Campaign IV WS2b (amendment A2): three new invented businesses, each e-mail under two schema variants.

    python data_b.py OUT_DIR [WS2_DATA_DIR]

Every business, product, code, person and e-mail is invented. The generator asserts no
overlap with WS2 (businesses, catalogs, codes, templates, names) when WS2_DATA_DIR is given
(default: benchmarks/open_models/campaign4/ws2/data).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as ws2  # noqa: E402

ROLES = ("order", "sku", "quantity", "action")
OPAQUE = {"order": "f1", "sku": "f2", "quantity": "f3", "action": "f4"}
INSTRUCTION = (
    "The catalog rows have the form 'product name: code'. For the code field, find the row whose product name "
    "matches the product in the e-mail and copy its code exactly (the part after the colon). Never put the "
    "product name in the code field."
)

BUSINESSES = {
    "D": {
        "name": "Marlow Garden Supply",
        "keys": {"order": "booking", "sku": "article_no", "quantity": "amount", "action": "wish"},
        "labels": {"return": "send-back", "exchange": "replacement", "reorder": "repeat-order"},
        "order_fmt": "MG#{n5}",
        "order_desc": "like MG#12345",
        "sku_fmt": "MGA{n5}",
        "sku_desc": "like MGA12345",
        "adj": ["Thorn", "Moss", "Clay", "Fern", "Slate", "Briar"],
        "noun": ["trowel", "planter", "hose", "rake", "seed tray", "watering can"],
    },
    "E": {
        "name": "Corrin Cycle Works",
        "keys": {"order": "reference", "sku": "part_number", "quantity": "qty", "action": "type"},
        "labels": {"return": "refund-return", "exchange": "trade", "reorder": "buy-again"},
        "order_fmt": "CCW-{n4}-{n2}",
        "order_desc": "like CCW-1234-56",
        "sku_fmt": "P-{n4}{l1}",
        "sku_desc": "like P-1234K",
        "adj": ["Rapid", "Vista", "Nimbus", "Talon", "Crest", "Drift"],
        "noun": ["saddle", "pedal", "chain", "helmet", "pump", "bell"],
    },
    "F": {
        "name": "Ostara Pet Goods",
        "keys": {"order": "invoice", "sku": "catalog_id", "quantity": "pieces", "action": "purpose"},
        "labels": {"return": "giveback", "exchange": "switch", "reorder": "again"},
        "order_fmt": "OPG{n2}/{n4}",
        "order_desc": "like OPG12/3456",
        "sku_fmt": "CID-{l2}-{n4}",
        "sku_desc": "like CID-AB-1234",
        "adj": ["Russet", "Dapple", "Sorrel", "Wisp", "Bramble", "Pebble"],
        "noun": ["leash", "feeder", "cat tree", "dog bed", "chew toy", "litter box"],
    },
}
TEMPLATES = [
    "Good morning {biz}. Order {order}: we need to {verb} {qty} units of {product}. Best, {name}",
    "{name} writing about {order} - could we {verb} {product}, {qty} in total?",
    "Hi there, {verb} request for {product} x {qty}. Order: {order}. Thanks! {name}",
]
NAMES = [
    "Odile Ferrand",
    "Bjorn Aas",
    "Nia Okonkwo",
    "Teodor Ilic",
    "Pia Lehto",
    "Ruben Akers",
    "Lin Zhao",
    "Esme Hart",
]
N_PER_BUSINESS = 40


def system_prompt(spec: dict, keys: dict) -> str:
    """The WS2 system prompt pattern (data.system_prompt), with the given key names."""
    lab = spec["labels"]
    return (
        f"You extract customer requests for {spec['name']} into JSON. Reply with only one JSON object with the keys "
        f'"{keys["order"]}" (string, the order reference, {spec["order_desc"]}), '
        f'"{keys["sku"]}" (string, the catalog code of the product, {spec["sku_desc"]}), '
        f'"{keys["quantity"]}" (integer) and '
        f'"{keys["action"]}" (one of "{lab["return"]}" = send the item back, '
        f'"{lab["exchange"]}" = exchange it for a new one, "{lab["reorder"]}" = order the same item again).'
    )


def catalog(spec: dict, rng: random.Random) -> list[dict]:
    products = [f"{a} {n}" for a in spec["adj"] for n in spec["noun"]]
    rng.shuffle(products)
    codes: set[str] = set()
    while len(codes) < len(products):
        codes.add(ws2._fill(spec["sku_fmt"], rng))
    ordered = sorted(codes)
    rng.shuffle(ordered)
    return [{"product": p, "sku": s} for p, s in zip(products, ordered, strict=True)]


def build(seed: int = 20261221) -> dict:
    rng = random.Random(seed)
    cats = {b: catalog(spec, rng) for b, spec in BUSINESSES.items()}
    orders: set[str] = set()
    items = []
    for b, spec in BUSINESSES.items():
        for i in range(N_PER_BUSINESS):
            item = cats[b][i % len(cats[b])]
            concept = rng.choice(ws2.CONCEPTS)
            qty = rng.randrange(1, 10)
            qtxt = ws2.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            while (order := ws2._fill(spec["order_fmt"], rng)) in orders:
                pass
            orders.add(order)
            tmpl = rng.choice(TEMPLATES)
            email = tmpl.format(
                biz=spec["name"],
                verb=rng.choice(ws2.VERBS[concept]),
                qty=qtxt,
                product=ws2.mention(item["product"], qty, rng),
                order=order,
                name=rng.choice(NAMES),
            )
            values = {"order": order, "sku": item["sku"], "quantity": qty, "action": spec["labels"][concept]}
            items.append(
                {
                    "id": f"b2-{b}-{i}",
                    "business": b,
                    "email": email,
                    "template": tmpl,
                    "values": values,
                    "expected": {
                        "semantic": {spec["keys"][r]: values[r] for r in ROLES},
                        "opaque": {OPAQUE[r]: values[r] for r in ROLES},
                    },
                }
            )
    variants = {}
    for v in ("semantic", "opaque"):
        variants[v] = {
            b: {
                "name": spec["name"],
                "keys": spec["keys"] if v == "semantic" else OPAQUE,
                "labels": spec["labels"],
                "order_desc": spec["order_desc"],
                "sku_desc": spec["sku_desc"],
                "system": system_prompt(spec, spec["keys"] if v == "semantic" else OPAQUE),
            }
            for b, spec in BUSINESSES.items()
        }
    return {"catalogs": cats, "items": items, "variants": variants, "instruction": INSTRUCTION}


def check(d: dict, ws2_dir: Path | None) -> None:
    # the prompt pattern is WS2's, unchanged
    for b in ws2.BUSINESSES:
        assert system_prompt(ws2.BUSINESSES[b], ws2.BUSINESSES[b]["keys"]) == ws2.system_prompt(b), b
    assert len({i["values"]["order"] for i in d["items"]}) == len(d["items"])
    for b, cat in d["catalogs"].items():
        assert len({c["sku"] for c in cat}) == len(cat) == 36, b
    codes = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    assert not any(c in i["email"] for i in d["items"] for c in codes)
    if ws2_dir is None:
        return
    old = {p.stem: json.loads(p.read_text()) for p in ws2_dir.glob("*.json") if p.stem != "manifest"}
    old_codes = {c["sku"] for cat in old["catalogs"].values() for c in cat}
    old_products = {c["product"].lower() for cat in old["catalogs"].values() for c in cat}
    old_rows = [r for k in ("train", "calibrate", "test_seen", "test_unseen_sku", "test_unseen_biz") for r in old[k]]
    assert not codes & old_codes
    assert not {c["product"].lower() for cat in d["catalogs"].values() for c in cat} & old_products
    assert not {b["name"] for b in old["businesses"].values()} & {s["name"] for s in BUSINESSES.values()}
    assert not set(TEMPLATES) & {r["template"] for r in old_rows}
    assert not set(NAMES) & {r["name"] for r in old_rows}
    old_keys = {k for b in old["businesses"].values() for k in b["keys"].values()}
    new_keys = {k for s in BUSINESSES.values() for k in s["keys"].values()}
    assert not new_keys & old_keys, new_keys & old_keys
    assert not set(OPAQUE.values()) & old_keys


def main() -> None:
    out = Path(sys.argv[1])
    old = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parents[2] / "benchmarks/open_models/campaign4/ws2/data"
    d = build()
    check(d, old)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"synthetic": True, "generator": "experiments/campaign4/ws2/data_b.py", "files": {}}
    for k, v in d.items():
        text = json.dumps(v, indent=1, ensure_ascii=False) + "\n"
        (out / f"{k}.json").write_text(text, encoding="utf-8")
        manifest["files"][k] = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    manifest["counts"] = {"items": len(d["items"]), "businesses": len(BUSINESSES)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

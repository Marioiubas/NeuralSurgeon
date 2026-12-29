"""Campaign IV WS3e (amendment A13): 600 new WS2-style extraction test items.

    python data3e.py OUT_DIR

The generator is WS3d's (ws3d/data3d.py) with a new seed, templates and names.

Businesses, catalogs, system prompts and the trained / held-out SKU split are read from the
committed WS2 data. Templates, customer names, the seed and every order reference are new.
The WS2 train, calibrate and probes files are copied unchanged (the 2-shot arm draws its
examples from train). Every business, product, code, person and e-mail is invented.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "ws2"))
import data as ws2data  # noqa: E402
import data_b  # noqa: E402

sys.path.insert(0, str(HERE.parent / "ws3d"))
import data3d  # noqa: E402

WS2_DATA = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws2" / "data"
WS3D_DATA = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws3d" / "data"
WS2B_ITEMS = ROOT / "benchmarks" / "open_models" / "campaign4" / "ws2b" / "data" / "items.json"
SEED = 5209
PER_SPLIT = 200

TEMPLATES = [
    "Hello {biz}, {name} here. I would like to {verb} {product}, {qty} in total, order {order}.",
    "Re: order {order}. I need to {verb} {qty} of the {product}. Thanks, {name}",
    "{name} writing about {order}: {verb} {product}, quantity {qty}, please.",
]
NAMES = [
    "Ottoline Varga",
    "Bao Tran",
    "Ifeoma Nwosu",
    "Aksel Ekdahl",
    "Marisol Ochoa",
    "Tadeusz Wrona",
    "Sachiko Moriyama",
    "Anouk Holmgren",
]
EARLIER_SOURCES = [
    HERE.parent / "ws2" / "data.py",
    HERE.parent / "ws2" / "data_b.py",
    HERE.parent / "ws5d" / "data5d.py",
    HERE.parent / "ws3d" / "data3d.py",
    ROOT / "experiments" / "personalization" / "campaign3" / "data.py",
    ROOT / "experiments" / "personalization" / "support_data.py",
]


def load_ws2() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in WS2_DATA.glob("*.json") if p.stem != "manifest"}


def build(d: dict) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    old_orders = {
        r["expected"][d["businesses"][r["business"]]["keys"]["order"]]
        for k in ("train", "calibrate", *ws2data_test_splits())
        for r in d[k]
    } | ws3d_orders(d)
    orders: set[str] = set()

    def order(biz: str) -> str:
        while True:
            o = ws2data._fill(ws2data.BUSINESSES[biz]["order_fmt"], rng)
            if o not in orders and o not in old_orders:
                orders.add(o)
                return o

    def row(rid: str, biz: str, item: dict) -> dict:
        b = d["businesses"][biz]
        concept = rng.choice(ws2data.CONCEPTS)
        qty = rng.randrange(1, 10)
        qtxt = ws2data.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
        name = rng.choice(NAMES)
        o = order(biz)
        tmpl = rng.choice(TEMPLATES)
        email = tmpl.format(
            biz=b["name"],
            verb=rng.choice(ws2data.VERBS[concept]),
            qty=qtxt,
            product=ws2data.mention(item["product"], qty, rng),
            order=o,
            name=name,
        )
        k = b["keys"]
        expected = {k["order"]: o, k["sku"]: item["sku"], k["quantity"]: qty, k["action"]: b["labels"][concept]}
        return {"id": rid, "business": biz, "email": email, "expected": expected, "template": tmpl, "name": name}

    cats = d["catalogs"]
    seen, unseen, ubiz = [], [], []
    for biz in ("A", "B"):
        train_set = set(d["businesses"][biz]["train_skus"])
        tr = [c for c in cats[biz] if c["sku"] in train_set]
        held = [c for c in cats[biz] if c["sku"] not in train_set]
        assert len(tr) == 24 and len(held) == 12
        for i in range(PER_SPLIT // 2):
            seen.append(row(f"e-ts-{biz}-{i}", biz, rng.choice(tr)))
        for i in range(PER_SPLIT // 2):
            unseen.append(row(f"e-tu-{biz}-{i}", biz, held[i % 12]))
    for i in range(PER_SPLIT):
        ubiz.append(row(f"e-tc-C-{i}", "C", cats["C"][i % 36]))
    return {"test_seen": seen, "test_unseen_sku": unseen, "test_unseen_biz": ubiz}


def ws3d_orders(d: dict) -> set[str]:
    return {
        r["expected"][d["businesses"][r["business"]]["keys"]["order"]]
        for k in ws2data_test_splits()
        for r in json.loads((WS3D_DATA / f"{k}.json").read_text())
    }


def ws2data_test_splits() -> tuple[str, ...]:
    return ("test_seen", "test_unseen_sku", "test_unseen_biz")


def check(d: dict, new: dict[str, list[dict]]) -> None:
    rows = [r for v in new.values() for r in v]
    old_rows = [r for k in ("train", "calibrate", *ws2data_test_splits()) for r in d[k]]
    old_rows_b = json.loads(WS2B_ITEMS.read_text())
    assert not set(TEMPLATES) & ({r["template"] for r in old_rows} | {r["template"] for r in old_rows_b})
    assert not set(TEMPLATES) & set(
        ws2data.TEMPLATES_TRAIN + ws2data.TEMPLATES_TEST + data_b.TEMPLATES + data3d.TEMPLATES
    )
    assert all("({qty}" not in t and "x{qty}" not in t for t in TEMPLATES)
    src = "".join(p.read_text() for p in EARLIER_SOURCES)
    for n in NAMES:
        for part in n.split():
            assert part not in src, part
    sku = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]  # noqa: E731
    tr_skus = {sku(r) for r in d["train"]} | {sku(r) for r in d["calibrate"]}
    assert {sku(r) for r in new["test_seen"]} <= tr_skus
    assert not {sku(r) for r in new["test_unseen_sku"]} & tr_skus
    assert all(r["business"] == "C" for r in new["test_unseen_biz"])
    key = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["order"]]  # noqa: E731
    new_orders = [key(r) for r in rows]
    assert len(new_orders) == len(set(new_orders))
    assert not set(new_orders) & ({key(r) for r in old_rows} | ws3d_orders(d))
    all_skus = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    assert not any(s in r["email"] for r in rows for s in all_skus)
    assert all(len(v) == PER_SPLIT for v in new.values())


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; WS3e data is written once")
    d = load_ws2()
    new = build(d)
    check(d, new)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("businesses", "catalogs", "train", "calibrate", "probes"):
        shutil.copyfile(WS2_DATA / f"{name}.json", out / f"{name}.json")
    for k, v in new.items():
        (out / f"{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}
    manifest = {
        "synthetic": True,
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A13",
        "generator": "experiments/campaign4/ws3e/data3e.py",
        "seed": SEED,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(files, indent=1))
    print("manifest", hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

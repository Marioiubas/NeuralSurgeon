"""Campaign IV WS3f (amendment A14): 600 extraction test items with realistic noise in the mention.

    python data3f.py OUT_DIR

Synthetic only: no real e-mail is used or imitated. Businesses, catalogs, system prompts, the SKU
split and training data are WS2's; templates and names are WS3e's; seed and order references are
new. Five perturbation types x 120 items, 40 per split. Every business, product, code, person and
e-mail is invented.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "ws2"))
sys.path.insert(0, str(HERE.parent / "ws3e"))
import data as ws2data  # noqa: E402
import data3e  # noqa: E402

B = ROOT / "benchmarks" / "open_models" / "campaign4"
WS2_DATA = B / "ws2" / "data"
EARLIER_TESTS = [B / "ws3d" / "data", B / "ws3e" / "data"]
SEED = 6311
TYPES = ("typo_noun", "typo_family", "synonym", "format", "distractor")
PER_TYPE_SPLIT = 40
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")
SYNONYMS = {
    "backpack": "rucksack",
    "compass": "orienteering tool",
    "hammock": "hanging bed",
    "lantern": "lamp",
    "stove": "burner",
    "tent": "shelter",
    "colander": "strainer",
    "grater": "zester",
    "ladle": "soup spoon",
    "skillet": "frying pan",
    "teapot": "tea kettle",
    "whisk": "beater",
    "binder": "ring folder",
    "desk lamp": "table light",
    "monitor stand": "screen riser",
    "notebook": "notepad",
    "shredder": "paper destroyer",
    "stapler": "staple gun",
}
FORMATS = ("possessive", "caps", "order", "joined")
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def plural(w: str) -> str:  # the same rule as ws2data.mention
    return w + ("es" if w.endswith(("ch", "sh", "s", "x")) else "s")


def typo(word: str, rng: random.Random, banned: set[str]) -> str:
    for _ in range(1000):
        i = rng.randrange(1, len(word) - 1)
        kind = rng.choice(("delete", "swap", "substitute"))
        if kind == "delete":
            w = word[:i] + word[i + 1 :]
        elif kind == "swap":
            if i + 1 >= len(word) - 1 or word[i] == word[i + 1]:
                continue
            w = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        else:
            c = rng.choice(LETTERS)
            if c == word[i].lower():
                continue
            w = word[:i] + c + word[i + 1 :]
        if w != word and w.lower() not in banned:
            return w
    raise RuntimeError(f"no typo for {word}")


def perturb(ptype: str, item: dict, others: list[str], qty: int, rng: random.Random, banned: set[str]) -> tuple:
    product = item["product"]
    family, noun = product.split(" ", 1)
    m = ws2data.mention(product, qty, rng)
    is_plural = m.lower() != product.lower()
    lower = m == product.lower()
    if ptype == "typo_noun":
        words = m.split(" ")
        j = rng.choice([k for k in range(1, len(words)) if len(words[k]) >= 4])
        words[j] = typo(words[j], rng, banned)
        return " ".join(words), None
    if ptype == "typo_family":
        words = m.split(" ")
        words[0] = typo(words[0], rng, banned)
        return " ".join(words), None
    if ptype == "synonym":
        syn = SYNONYMS[noun]
        if is_plural:
            parts = syn.split(" ")
            syn = " ".join([*parts[:-1], plural(parts[-1])])
        return f"{family.lower() if lower else family} {syn}", None
    if ptype == "format":
        f = rng.choice(FORMATS)
        if f == "possessive":
            return (m + "'" if is_plural else m + "'s"), f
        if f == "caps":
            return m.upper() + "!!", f
        if f == "order":
            first, rest = m.split(" ", 1)
            return f"{rest} from the {first} range", f
        return "".join(w[:1].upper() + w[1:] for w in m.split(" ")), f
    other = rng.choice(others)
    return f"{m}, not the {other} {noun}", None


def build(d: dict) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    used = {
        r["expected"][d["businesses"][r["business"]]["keys"]["order"]]
        for k in ("train", "calibrate", *SPLITS)
        for r in d[k]
    }
    for p in EARLIER_TESTS:
        for s in SPLITS:
            for r in json.loads((p / f"{s}.json").read_text()):
                used.add(r["expected"][d["businesses"][r["business"]]["keys"]["order"]])
    orders: set[str] = set()
    banned = {
        t
        for cat in d["catalogs"].values()
        for c in cat
        for t in re.findall(r"[a-z0-9]+", c["product"].lower())
    }

    def order(biz: str) -> str:
        while True:
            o = ws2data._fill(ws2data.BUSINESSES[biz]["order_fmt"], rng)
            if o not in orders and o not in used:
                orders.add(o)
                return o

    def row(rid: str, biz: str, item: dict, ptype: str) -> dict:
        b = d["businesses"][biz]
        concept = rng.choice(ws2data.CONCEPTS)
        qty = rng.randrange(1, 10)
        qtxt = ws2data.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
        family = item["product"].split(" ", 1)[0]
        fams = sorted({c["product"].split(" ", 1)[0] for c in d["catalogs"][biz]} - {family})
        mention, fmt = perturb(ptype, item, fams, qty, rng, banned)
        name = rng.choice(data3e.NAMES)
        o = order(biz)
        tmpl = rng.choice(data3e.TEMPLATES)
        email = tmpl.format(
            biz=b["name"], verb=rng.choice(ws2data.VERBS[concept]), qty=qtxt, product=mention, order=o, name=name
        )
        k = b["keys"]
        expected = {k["order"]: o, k["sku"]: item["sku"], k["quantity"]: qty, k["action"]: b["labels"][concept]}
        return {
            "id": rid,
            "business": biz,
            "email": email,
            "expected": expected,
            "template": tmpl,
            "name": name,
            "ptype": ptype,
            "format": fmt,
        }

    cats = d["catalogs"]
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for t in TYPES:
        for biz in ("A", "B"):
            train_set = set(d["businesses"][biz]["train_skus"])
            tr = [c for c in cats[biz] if c["sku"] in train_set]
            held = [c for c in cats[biz] if c["sku"] not in train_set]
            assert len(tr) == 24 and len(held) == 12
            for i in range(PER_TYPE_SPLIT // 2):
                out["test_seen"].append(row(f"m-ts-{t}-{biz}-{i}", biz, rng.choice(tr), t))
            for i in range(PER_TYPE_SPLIT // 2):
                out["test_unseen_sku"].append(row(f"m-tu-{t}-{biz}-{i}", biz, held[i % 12], t))
        for i in range(PER_TYPE_SPLIT):
            out["test_unseen_biz"].append(row(f"m-tc-{t}-C-{i}", "C", rng.choice(cats["C"]), t))
    return out


def check(d: dict, new: dict[str, list[dict]]) -> None:
    rows = [r for v in new.values() for r in v]
    assert len(rows) == 600
    for s in SPLITS:
        for t in TYPES:
            assert sum(r["ptype"] == t for r in new[s]) == PER_TYPE_SPLIT, (s, t)
    sku = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]  # noqa: E731
    tr_skus = {sku(r) for r in d["train"]} | {sku(r) for r in d["calibrate"]}
    assert {sku(r) for r in new["test_seen"]} <= tr_skus
    assert not {sku(r) for r in new["test_unseen_sku"]} & tr_skus
    assert all(r["business"] == "C" for r in new["test_unseen_biz"])
    orders = [r["expected"][d["businesses"][r["business"]]["keys"]["order"]] for r in rows]
    assert len(orders) == len(set(orders))
    all_skus = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    assert not any(s in r["email"] for r in rows for s in all_skus)
    for r in rows:
        if r["ptype"] == "synonym":
            prod = next(c["product"] for c in d["catalogs"][r["business"]] if c["sku"] == sku(r))
            assert prod.split(" ", 1)[1].lower() not in r["email"].lower(), r["email"]


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; WS3f data is written once")
    d = {p.stem: json.loads(p.read_text()) for p in WS2_DATA.glob("*.json") if p.stem != "manifest"}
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
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A14",
        "generator": "experiments/campaign4/ws3f/data3f.py",
        "seed": SEED,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()

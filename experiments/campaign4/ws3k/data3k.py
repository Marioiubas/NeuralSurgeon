"""Campaign IV WS3k (amendment A20): 1,200 clear and unclear English and Greek requests.

    python data3k.py OUT_DIR

Synthetic only. Businesses, catalogs, system prompts, the SKU split and training data are WS2's.
All wording comes from test_lexicon.json (written by an independent subagent before this file)
except names (WS3e), English verbs and number words (WS2) and the noise forms (WS3f). Per split:
240 clear, 160 unclear. In a distractor item the excluded product differs from the wanted one
in the family or, with equal chance, in the noun.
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
sys.path.insert(0, str(HERE.parent / "ws3g"))
import data3g  # noqa: E402

ws2data, data3e, data3f = data3g.ws2data, data3g.data3e, data3g.data3f
B, WS2_DATA, SPLITS = data3g.B, data3g.WS2_DATA, data3g.SPLITS
EARLIER_TESTS = [*data3g.EARLIER_TESTS, B / "ws3g" / "data", B / "ws3h" / "data"]
LEXICON = HERE / "test_lexicon.json"
SEED = 9463
CLEAR = {"en_plain": 40, "en_syn": 60, "en_noise": 40, "distractor:en": 20, "distractor:el": 20, "el": 60}
UNCLEAR = {
    "noun_only": 10,
    "family_only": 10,
    "two_family": 10,
    "no_product": 10,
    "unknown_family": 10,
    "two_noun": 15,
    "negated_only": 15,
}
NEW_KINDS = ("two_noun", "negated_only")
PER_SPLIT = {**CLEAR, **{f"{k}:{lg}": n for k, n in UNCLEAR.items() for lg in ("en", "el")}}


def build(d: dict, lex: dict) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    keys = lambda biz: d["businesses"][biz]["keys"]  # noqa: E731
    used = {r["expected"][keys(r["business"])["order"]] for k in ("train", "calibrate", *SPLITS) for r in d[k]}
    for p in EARLIER_TESTS:
        for s in SPLITS:
            used |= {r["expected"][keys(r["business"])["order"]] for r in json.loads((p / f"{s}.json").read_text())}
    banned = {t for cat in d["catalogs"].values() for c in cat for t in re.findall(r"[a-z0-9]+", c["product"].lower())}

    def order(biz: str) -> str:
        while True:
            o = ws2data._fill(ws2data.BUSINESSES[biz]["order_fmt"], rng)
            if o not in used:
                used.add(o)
                return o

    def row(rid: str, biz: str, item: dict, t: str) -> dict:
        b, cat = d["businesses"][biz], d["catalogs"][biz]
        kind, _, lg = t.partition(":")
        clear = t in CLEAR
        lang = "el" if "el" in (t, lg) else "en"
        concept = rng.choice(ws2data.CONCEPTS)
        qty = rng.randrange(1, 10)
        num = "pl" if qty > 1 else "sg"
        family, noun = item["product"].split(" ", 1)
        fams = sorted({c["product"].split(" ", 1)[0] for c in cat} - {family})
        nouns = sorted({c["product"].split(" ", 1)[1] for c in cat} - {noun})
        code = {c["product"]: c["sku"] for c in cat}

        def name_of(n: str, form: str) -> str:
            """A noun as written in this item's language."""
            if lang == "el":
                return rng.choice(lex["nouns"][n]["el"])[form]
            return data3f.plural(n) if form == "pl" else n

        sub, term, cand = None, None, None
        if t == "en_plain":
            mention = ws2data.mention(item["product"], qty, rng)
        elif t in ("en_syn", "el"):
            w = rng.choice(lex["nouns"][noun][lang])
            mention, term = f"{family} {w[num]}", w["sg"]
        elif t == "en_noise":
            sub = rng.choice(data3g.NOISE_TYPES)
            mention, fmt = data3f.perturb(sub, item, fams, qty, rng, banned)
            sub = sub if fmt is None else f"format:{fmt}"
        elif kind == "distractor":
            if rng.random() < 0.5:
                sub, other = "other_family", f"{rng.choice(fams)} {name_of(noun, 'sg')}"
            else:
                sub, other = "other_noun", f"{family} {name_of(rng.choice(nouns), 'sg')}"
            pattern = rng.choice(lex["contrast"][lang])
            mention = pattern.format(target=f"{family} {name_of(noun, num)}", other=other)
        elif kind == "noun_only":
            mention = name_of(noun, num)
            cand = [code[f"{f} {noun}"] for f in (family, *fams)]
        elif kind == "family_only":
            mention = f"{family} {lex[f'{lang}_item'][num]}"
            cand = [code[f"{family} {n}"] for n in (noun, *nouns)]
        elif kind == "two_family":
            other = rng.choice(fams)
            mention = f"{family} {'ή' if lang == 'el' else 'or'} {other} {name_of(noun, num)}"
            cand = [code[f"{family} {noun}"], code[f"{other} {noun}"]]
        elif kind == "two_noun":
            other = rng.choice(nouns)
            pair = [noun, other]
            rng.shuffle(pair)
            mention = rng.choice(lex["two_noun"][lang]).format(
                family=family, noun1=name_of(pair[0], "sg"), noun2=name_of(pair[1], "sg")
            )
            cand = [code[f"{family} {noun}"], code[f"{family} {other}"]]
        elif kind == "no_product":
            mention = rng.choice(lex["vague"][lang])
        elif kind == "unknown_family":
            mention = f"{rng.choice(lex['unsold_families'])} {name_of(noun, num)}"
        elif kind == "negated_only":
            mention = rng.choice(lex["negated_only"][lang]).format(other=f"{family} {name_of(noun, 'sg')}")
        else:
            raise ValueError(t)
        if lang == "el":
            qtxt = data3g.EL_NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            verb = rng.choice(lex["el_verbs"][concept])
        else:
            qtxt = ws2data.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            verb = rng.choice(ws2data.VERBS[concept])
        tmpl = rng.choice(lex[f"{lang}_templates"])
        o, name = order(biz), rng.choice(data3e.NAMES)
        email = tmpl.format(biz=b["name"], verb=verb, qty=qtxt, product=mention, order=o, name=name)
        k = b["keys"]
        expected = {
            k["order"]: o,
            k["sku"]: item["sku"] if clear else None,
            k["quantity"]: qty,
            k["action"]: b["labels"][concept],
        }
        return {
            "id": rid, "business": biz, "email": email, "expected": expected, "template": tmpl, "name": name,
            "clear": clear, "ptype": kind, "kind": sub, "lang": lang, "term": term, "mention": mention,
            "candidates": cand,
        }  # fmt: skip

    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for t, n in PER_SPLIT.items():
        tag = t.replace(":", "-")
        for biz, seen, held_n in (("A", (n + 1) // 2, n // 2), ("B", n // 2, (n + 1) // 2)):
            train_set = set(d["businesses"][biz]["train_skus"])
            tr = [c for c in d["catalogs"][biz] if c["sku"] in train_set]
            held = [c for c in d["catalogs"][biz] if c["sku"] not in train_set]
            for i in range(seen):
                out["test_seen"].append(row(f"k-ts-{tag}-{biz}-{i}", biz, rng.choice(tr), t))
            for i in range(held_n):
                out["test_unseen_sku"].append(row(f"k-tu-{tag}-{biz}-{i}", biz, rng.choice(held), t))
        for i in range(n):
            out["test_unseen_biz"].append(row(f"k-tc-{tag}-C-{i}", "C", rng.choice(d["catalogs"]["C"]), t))
    return out


def check(d: dict, new: dict[str, list[dict]]) -> None:
    rows = [r for v in new.values() for r in v]
    assert len(rows) == 1200 and sum(r["clear"] for r in rows) == 720
    assert all(len(v) == 400 for v in new.values())
    for k, n in UNCLEAR.items():
        for lg in ("en", "el"):
            assert sum(r["ptype"] == k and r["lang"] == lg for r in rows) == 3 * n
    sku = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]  # noqa: E731
    tr_skus = {sku(r) for r in d["train"]} | {sku(r) for r in d["calibrate"]}
    assert {sku(r) for r in new["test_seen"] if r["clear"]} <= tr_skus
    assert not {sku(r) for r in new["test_unseen_sku"] if r["clear"]} & tr_skus
    assert all(r["business"] == "C" for r in new["test_unseen_biz"])
    orders = [r["expected"][d["businesses"][r["business"]]["keys"]["order"]] for r in rows]
    assert len(set(orders)) == len(orders)
    assert len({(r["business"], r["email"]) for r in rows}) == len(rows)
    skus = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    size = {"noun_only": 6, "family_only": 6, "two_family": 2, "two_noun": 2}
    for r in rows:
        assert "{" not in r["email"] and not any(s in r["email"] for s in skus), r["email"]
        assert (sku(r) is not None) == r["clear"]
        if r["ptype"] in size:
            assert len(set(r["candidates"])) == size[r["ptype"]], r
        else:
            assert r["candidates"] is None


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; WS3k data is written once")
    d = {p.stem: json.loads(p.read_text()) for p in WS2_DATA.glob("*.json") if p.stem != "manifest"}
    new = build(d, json.loads(LEXICON.read_text()))
    check(d, new)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("businesses", "catalogs", "train", "calibrate", "probes"):
        shutil.copyfile(WS2_DATA / f"{name}.json", out / f"{name}.json")
    for k, v in new.items():
        (out / f"{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}
    manifest = {
        "synthetic": True,
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A20",
        "generator": "experiments/campaign4/ws3k/data3k.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "lexicon_sha256": hashlib.sha256(LEXICON.read_bytes()).hexdigest(),
        "seed": SEED,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()

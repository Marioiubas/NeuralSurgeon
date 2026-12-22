"""Campaign IV WS3h (amendment A16): 720 clear and unclear English and Greek requests.

    python data3h.py OUT_DIR

Synthetic only. Businesses, catalogs, system prompts, the SKU split and training data are WS2's.
Templates, Greek verbs, synonyms, Greek terms, vague phrases and unsold family names come from
test_lexicon.json (written by an independent subagent before this file); names are WS3e's and
the noise and distractor forms are WS3f's. Per split: 140 clear, 100 unclear (see PER_SPLIT).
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
EARLIER_TESTS = [*data3g.EARLIER_TESTS, B / "ws3g" / "data"]
LEXICON = HERE / "test_lexicon.json"
SEED = 8521
CLEAR = {"en_plain": 20, "en_syn": 40, "en_noise": 20, "distractor": 20, "el": 40}
UNCLEAR = ("noun_only", "family_only", "two_family", "no_product", "unknown_family")
UNSEEN_KINDS = ("no_product", "unknown_family")
PER_SPLIT = {**CLEAR, **{f"{k}:{lg}": 10 for k in UNCLEAR for lg in ("en", "el")}}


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
        clear = kind in CLEAR
        lang = "el" if t == "el" or lg == "el" else "en"
        concept = rng.choice(ws2data.CONCEPTS)
        qty = rng.randrange(1, 10)
        num = "pl" if qty > 1 else "sg"
        family, noun = item["product"].split(" ", 1)
        fams = sorted({c["product"].split(" ", 1)[0] for c in cat} - {family})
        sub, term = None, None
        if t == "el":
            w = rng.choice(lex["nouns"][noun]["el"])
            mention, term = f"{family} {w[num]}", w["sg"]
        elif t == "en_plain":
            mention = ws2data.mention(item["product"], qty, rng)
        elif t == "en_syn":
            w = rng.choice(lex["nouns"][noun]["en"])
            mention, term = f"{family} {w[num]}", w["sg"]
        elif t == "en_noise":
            sub = rng.choice(data3g.NOISE_TYPES)
            mention, fmt = data3f.perturb(sub, item, fams, qty, rng, banned)
            sub = sub if fmt is None else f"format:{fmt}"
        elif t == "distractor":
            mention, _ = data3f.perturb("distractor", item, fams, qty, rng, banned)
        else:
            if lang == "el":
                w = rng.choice(lex["nouns"][noun]["el"])
                n, term, one = w[num], w["sg"], lex["el_item"][num]
            else:
                n, one = (data3f.plural(noun), "items") if qty > 1 else (noun, "item")
            if kind == "noun_only":
                mention = n
                cand = [c["sku"] for c in cat if c["product"].split(" ", 1)[1] == noun]
            elif kind == "family_only":
                mention, term = f"{family} {one}", None
                cand = [c["sku"] for c in cat if c["product"].split(" ", 1)[0] == family]
            elif kind == "two_family":
                other = rng.choice(fams)
                mention = f"{family} {'ή' if lang == 'el' else 'or'} {other} {n}"
                cand = [c["sku"] for c in cat if c["product"] in (f"{family} {noun}", f"{other} {noun}")]
            elif kind == "no_product":
                mention, term, cand = rng.choice(lex["vague"][lang]), None, None
            else:
                mention, cand = f"{rng.choice(lex['unsold_families'])} {n}", None
        if lang == "el":
            qtxt = data3g.EL_NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            tmpl, verb = rng.choice(lex["el_templates"]), rng.choice(lex["el_verbs"][concept])
        else:
            qtxt = ws2data.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            tmpl, verb = rng.choice(lex["en_templates"]), rng.choice(ws2data.VERBS[concept])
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
            "candidates": None if clear else cand,
        }  # fmt: skip

    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for t, n in PER_SPLIT.items():
        tag = t.replace(":", "-")
        for biz in ("A", "B"):
            train_set = set(d["businesses"][biz]["train_skus"])
            tr = [c for c in d["catalogs"][biz] if c["sku"] in train_set]
            held = [c for c in d["catalogs"][biz] if c["sku"] not in train_set]
            for i in range(n // 2):
                out["test_seen"].append(row(f"h-ts-{tag}-{biz}-{i}", biz, rng.choice(tr), t))
            for i in range(n // 2):
                out["test_unseen_sku"].append(row(f"h-tu-{tag}-{biz}-{i}", biz, rng.choice(held), t))
        for i in range(n):
            out["test_unseen_biz"].append(row(f"h-tc-{tag}-C-{i}", "C", rng.choice(d["catalogs"]["C"]), t))
    return out


def check(d: dict, new: dict[str, list[dict]]) -> None:
    rows = [r for v in new.values() for r in v]
    assert len(rows) == 720 and sum(r["clear"] for r in rows) == 420
    for k in UNCLEAR:
        for lg in ("en", "el"):
            assert sum(r["ptype"] == k and r["lang"] == lg for r in rows) == 30
    sku = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]  # noqa: E731
    tr_skus = {sku(r) for r in d["train"]} | {sku(r) for r in d["calibrate"]}
    assert {sku(r) for r in new["test_seen"] if r["clear"]} <= tr_skus
    assert not {sku(r) for r in new["test_unseen_sku"] if r["clear"]} & tr_skus
    assert all(r["business"] == "C" for r in new["test_unseen_biz"])
    orders = [r["expected"][d["businesses"][r["business"]]["keys"]["order"]] for r in rows]
    assert len(set(orders)) == len(orders)
    assert len({(r["business"], r["email"]) for r in rows}) == len(rows)
    skus = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    size = {"noun_only": 6, "family_only": 6, "two_family": 2}
    for r in rows:
        assert "{" not in r["email"] and not any(s in r["email"] for s in skus), r["email"]
        assert (sku(r) is not None) == r["clear"]
        if r["ptype"] in size:
            assert len(r["candidates"]) == size[r["ptype"]], r


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; WS3h data is written once")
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
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A16",
        "generator": "experiments/campaign4/ws3h/data3h.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "lexicon_sha256": hashlib.sha256(LEXICON.read_bytes()).hexdigest(),
        "seed": SEED,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()

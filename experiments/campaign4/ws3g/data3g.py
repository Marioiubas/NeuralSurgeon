"""Campaign IV WS3g (amendment A15): 720 English and Greek extraction test items.

    python data3g.py OUT_DIR

Synthetic only. Businesses, catalogs, system prompts, the SKU split and training data are WS2's.
English templates and customer names are WS3e's; the Greek templates, Greek verbs and every
synonym or Greek term come from test_lexicon.json (written by an independent subagent before
this file). The seed and order references are new. Types per split: en_syn 80, el 80,
en_noise 40, ambiguous 40.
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
sys.path.insert(0, str(HERE.parent / "ws3f"))
import data as ws2data  # noqa: E402
import data3e  # noqa: E402
import data3f  # noqa: E402

B = ROOT / "benchmarks" / "open_models" / "campaign4"
WS2_DATA = B / "ws2" / "data"
EARLIER_TESTS = [B / "ws3d" / "data", B / "ws3e" / "data", B / "ws3f" / "data"]
LEXICON = HERE / "test_lexicon.json"
SEED = 7417
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")
PER_SPLIT = {"en_syn": 80, "el": 80, "en_noise": 40, "ambiguous": 40}
NOISE_TYPES = ("typo_noun", "typo_family", "format")
AMBIGUOUS_KINDS = ("noun_only", "family_only", "two_family")
EL_NUMBER_WORDS = ["ένα", "δύο", "τρία", "τέσσερα", "πέντε", "έξι", "επτά", "οκτώ", "εννέα"]


def build(d: dict, lex: dict) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    keys = lambda biz: d["businesses"][biz]["keys"]  # noqa: E731
    used = {r["expected"][keys(r["business"])["order"]] for k in ("train", "calibrate", *SPLITS) for r in d[k]}
    for p in EARLIER_TESTS:
        for s in SPLITS:
            for r in json.loads((p / f"{s}.json").read_text()):
                used.add(r["expected"][keys(r["business"])["order"]])
    orders: set[str] = set()
    banned = {t for cat in d["catalogs"].values() for c in cat for t in re.findall(r"[a-z0-9]+", c["product"].lower())}

    def order(biz: str) -> str:
        while True:
            o = ws2data._fill(ws2data.BUSINESSES[biz]["order_fmt"], rng)
            if o not in orders and o not in used:
                orders.add(o)
                return o

    def row(rid: str, biz: str, item: dict, ptype: str, amb_kind: str | None = None) -> dict:
        b = d["businesses"][biz]
        concept = rng.choice(ws2data.CONCEPTS)
        qty = rng.randrange(1, 10)
        family, noun = item["product"].split(" ", 1)
        fams = sorted({c["product"].split(" ", 1)[0] for c in d["catalogs"][biz]} - {family})
        o = order(biz)
        name = rng.choice(data3e.NAMES)
        extra: dict = {"ptype": ptype, "kind": None, "term": None, "lang": "en"}
        if ptype == "el":
            term = rng.choice(lex["nouns"][noun]["el"])
            mention = f"{family} {term['pl'] if qty > 1 else term['sg']}"
            qtxt = EL_NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            tmpl = rng.choice(lex["el_templates"])
            verb = rng.choice(lex["el_verbs"][concept])
            extra |= {"term": term["sg"], "lang": "el"}
        else:
            qtxt = ws2data.NUMBER_WORDS[qty - 1] if rng.random() < 0.3 else str(qty)
            tmpl = rng.choice(data3e.TEMPLATES)
            verb = rng.choice(ws2data.VERBS[concept])
            if ptype == "en_syn":
                term = rng.choice(lex["nouns"][noun]["en"])
                use_pl = qty > 1 and rng.random() < 0.5
                mention = f"{family} {term['pl'] if use_pl else term['sg']}"
                extra["term"] = term["sg"]
            elif ptype == "en_noise":
                kind = rng.choice(NOISE_TYPES)
                mention, fmt = data3f.perturb(kind, item, fams, qty, rng, banned)
                extra["kind"] = kind if fmt is None else f"format:{fmt}"
            else:
                pl = qty > 1
                n = data3f.plural(noun) if pl else noun
                if amb_kind == "noun_only":
                    mention = n
                elif amb_kind == "family_only":
                    mention = f"{family} {'items' if pl else 'item'}"
                else:
                    mention = f"{family} or {rng.choice(fams)} {n}"
                extra["kind"] = amb_kind
        email = tmpl.format(biz=b["name"], verb=verb, qty=qtxt, product=mention, order=o, name=name)
        k = b["keys"]
        sku = None if ptype == "ambiguous" else item["sku"]
        expected = {k["order"]: o, k["sku"]: sku, k["quantity"]: qty, k["action"]: b["labels"][concept]}
        return {
            "id": rid,
            "business": biz,
            "email": email,
            "expected": expected,
            "template": tmpl,
            "name": name,
            **extra,
        }

    cats = d["catalogs"]
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for t, n in PER_SPLIT.items():
        if t == "ambiguous":  # one cycle over all 120 ambiguous items: 40 of each kind
            kinds = {s: [AMBIGUOUS_KINDS[(j * n + i) % 3] for i in range(n)] for j, s in enumerate(SPLITS)}
        else:
            kinds = {s: [None] * n for s in SPLITS}
        for biz in ("A", "B"):
            train_set = set(d["businesses"][biz]["train_skus"])
            tr = [c for c in cats[biz] if c["sku"] in train_set]
            held = [c for c in cats[biz] if c["sku"] not in train_set]
            for i in range(n // 2):
                kk = kinds["test_seen"][i if biz == "A" else n // 2 + i]
                out["test_seen"].append(row(f"g-ts-{t}-{biz}-{i}", biz, rng.choice(tr), t, kk))
            for i in range(n // 2):
                kk = kinds["test_unseen_sku"][i if biz == "A" else n // 2 + i]
                out["test_unseen_sku"].append(row(f"g-tu-{t}-{biz}-{i}", biz, held[i % 12], t, kk))
        for i in range(n):
            out["test_unseen_biz"].append(
                row(f"g-tc-{t}-C-{i}", "C", rng.choice(cats["C"]), t, kinds["test_unseen_biz"][i])
            )
    return out


def check(d: dict, new: dict[str, list[dict]]) -> None:
    rows = [r for v in new.values() for r in v]
    assert len(rows) == 720
    for s in SPLITS:
        for t, n in PER_SPLIT.items():
            assert sum(r["ptype"] == t for r in new[s]) == n, (s, t)
    amb = [r for r in rows if r["ptype"] == "ambiguous"]
    assert all(sum(r["kind"] == k for r in amb) == 40 for k in AMBIGUOUS_KINDS)
    sku = lambda r: r["expected"][d["businesses"][r["business"]]["keys"]["sku"]]  # noqa: E731
    tr_skus = {sku(r) for r in d["train"]} | {sku(r) for r in d["calibrate"]}
    unamb = {s: [r for r in v if r["ptype"] != "ambiguous"] for s, v in new.items()}
    assert {sku(r) for r in unamb["test_seen"]} <= tr_skus
    assert not {sku(r) for r in unamb["test_unseen_sku"]} & tr_skus
    assert all(r["business"] == "C" for r in new["test_unseen_biz"])
    orders = [r["expected"][d["businesses"][r["business"]]["keys"]["order"]] for r in rows]
    assert len(orders) == len(set(orders))
    all_skus = {c["sku"] for cat in d["catalogs"].values() for c in cat}
    assert not any(s in r["email"] for r in rows for s in all_skus)
    for r in rows:
        if r["ptype"] in ("en_syn", "el"):
            prod = next(c["product"] for c in d["catalogs"][r["business"]] if c["sku"] == sku(r))
            assert prod.split(" ", 1)[1].lower() not in r["email"].lower(), r["email"]
        assert "{" not in r["email"], r["email"]


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; WS3g data is written once")
    d = {p.stem: json.loads(p.read_text()) for p in WS2_DATA.glob("*.json") if p.stem != "manifest"}
    lex = json.loads(LEXICON.read_text())
    new = build(d, lex)
    check(d, new)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("businesses", "catalogs", "train", "calibrate", "probes"):
        shutil.copyfile(WS2_DATA / f"{name}.json", out / f"{name}.json")
    for k, v in new.items():
        (out / f"{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.json"))}
    manifest = {
        "synthetic": True,
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A15",
        "generator": "experiments/campaign4/ws3g/data3g.py",
        "lexicon_sha256": hashlib.sha256(LEXICON.read_bytes()).hexdigest(),
        "seed": SEED,
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()

"""Greek language review packet and checker (protocol amendment A18).

    python packet.py build OUT_DIR                 # writes greek_review.csv (blank) and intended.json
    python packet.py check OUT_DIR FILLED.csv      # completeness only, then agreement with the intended meaning

The answers must come from a person fluent in Greek. This script never writes an answer, and the
CSV does not show the intended meaning, which is kept in intended.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
C4 = HERE.parent
B = ROOT / "benchmarks" / "open_models" / "campaign4"
SEED = 9137
ACTIONS = ["send the item back", "exchange it for a new one", "order the same item again"]
ACTION_OF = dict(zip(("return", "exchange", "reorder"), ACTIONS, strict=True))
UNCLEAR = "other / not clear"
COLUMNS = ["id", "question", "greek_text", "choose_one_of", "answer", "natural_greek_yes_no", "correction", "comment"]
SPLITS = ("test_seen", "test_unseen_sku", "test_unseen_biz")


def intended_rows() -> list[dict]:
    lex = {s: json.loads((C4 / s / "test_lexicon.json").read_text()) for s in ("ws3g", "ws3h")}
    alias = json.loads((C4 / "ws3g" / "aliases.json").read_text())["aliases"]
    catalogs = json.loads((B / "ws3h" / "data" / "catalogs.json").read_text())
    shops = [sorted({c["product"].split(" ", 1)[1].lower() for c in cat}) for cat in catalogs.values()]
    rows: list[dict] = []

    def add(kind: str, q: str, text: str, options: list[str], want: str) -> None:
        rows.append({"kind": kind, "question": q, "greek_text": text, "options": [*options, UNCLEAR], "intended": want})

    seen: set[tuple[str, str]] = set()
    for nouns in shops:
        for n in nouns:
            for t in [t for s in lex.values() for t in s["nouns"][n]["el"]]:
                if (n, t["sg"]) not in seen:
                    seen.add((n, t["sg"]))
                    q = "Which product would a customer mean? (one / several, as after a verb)"
                    add("term", q, f"{t['sg']} / {t['pl']}", nouns, n)
            for a in alias[n]["el"]:
                if (n, a) not in seen:
                    seen.add((n, a))
                    add("term", "Which product would a customer mean?", a, nouns, n)
    verbs: dict[str, str] = {}
    for s in lex.values():
        for c, vs in s["el_verbs"].items():
            verbs |= dict.fromkeys(vs, c)
    for v, c in verbs.items():
        add("verb", "What does the customer want?", f"Θα ήθελα να {v} το προϊόν.", ACTIONS, ACTION_OF[c])
    fill = {"biz": "Lumen Office Co", "name": "Bao Tran", "verb": "επιστρέψω", "qty": "2", "order": "LO/12345"}
    fill["product"] = "Quartz [προϊόν]"
    for s in lex.values():
        for t in s["el_templates"]:
            q = "Is this e-mail understandable? ([προϊόν] stands for a product)"
            add("template", q, t.format(**fill), ["yes", "no"], "yes")
    for v in lex["ws3h"]["vague"]["el"]:
        opts = ["yes, a type of product is named", "no, no type of product is named"]
        add("phrase", "Does this tell the shop which type of product it was?", v, opts, opts[1])
    item = lex["ws3h"]["el_item"]
    opts = ["product or item in general", "one specific product"]
    add("phrase", "What does this mean? (one / several)", f"{item['sg']} / {item['pl']}", opts, opts[0])
    for k in ("question", "question_open"):
        opts = ["asks which product the customer means", "asks something else"]
        text = lex["ws3h"][k]["el"].format(options="Fjord tent, Polar tent")
        add("question", "The shop writes this to the customer. What does it do?", text, opts, opts[0])
    rng = random.Random(SEED)
    for s in ("ws3g", "ws3h"):
        data = B / s / "data"
        biz = json.loads((data / "businesses.json").read_text())
        pool: dict[str, list] = {}
        for sp in SPLITS:
            for r in json.loads((data / f"{sp}.json").read_text()):
                if r["lang"] == "el":
                    vs = [v for c in lex[s]["el_verbs"].values() for v in c if v in r["email"]]
                    pool.setdefault(max(vs, key=len), []).append(r)
        for v in sorted(pool):
            for r in rng.sample(pool[v], 3):
                b = biz[r["business"]]
                label = r["expected"][b["keys"]["action"]]
                concept = next(c for c, x in b["labels"].items() if x == label)
                add("email", "What does the customer want?", r["email"], ACTIONS, ACTION_OF[concept])
    kinds = ("term", "verb", "phrase", "question", "template", "email")
    rng = random.Random(SEED)
    rng.shuffle(rows)  # mixed within each kind, and numbered afterwards, so neither order nor id gives a hint
    rows.sort(key=lambda r: kinds.index(r["kind"]))
    for i, r in enumerate(rows):
        r["id"] = f"{r['kind']}-{i + 1:03d}"
    return rows


def build(out: Path) -> None:
    if (out / "greek_review.csv").exists():
        raise SystemExit("the packet exists; it is built once")
    out.mkdir(parents=True, exist_ok=True)
    rows = intended_rows()
    with (out / "greek_review.csv").open("w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel shows Greek
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerow(["about-1", "Your name or initials", "", "", "", "", "", ""])
        w.writerow(["about-2", "How well do you know Greek?", "", "native | fluent | other", "", "", "", ""])
        w.writerow(["about-3", "Did you answer every row yourself, without AI tools?", "", "yes | no", "", "", "", ""])
        for r in rows:
            w.writerow([r["id"], r["question"], r["greek_text"], " | ".join(r["options"]), "", "", "", ""])
    (out / "intended.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(len(rows), counts)


def check(out: Path, filled: Path) -> int:
    want = {r["id"]: r for r in json.loads((out / "intended.json").read_text())}
    with filled.open(newline="", encoding="utf-8-sig") as f:
        got = {r["id"]: r for r in csv.DictReader(f)}
    clean = lambda r, k: (r.get(k) or "").strip()  # noqa: E731
    problems = [f"{i}: row missing" for i in want if i not in got]
    for k in ("about-1", "about-2", "about-3"):
        if k not in got or not clean(got[k], "answer"):
            problems.append(f"{k}: not answered")
    if "about-2" in got and clean(got["about-2"], "answer").lower() not in ("native", "fluent"):
        problems.append("about-2: the reviewer must be a native or fluent speaker")
    if "about-3" in got and clean(got["about-3"], "answer").lower() != "yes":
        problems.append("about-3: the review must be done by the person, without AI tools")
    for i, r in want.items():
        if i not in got:
            continue
        if got[i]["greek_text"].strip().replace("\r\n", "\n") != r["greek_text"].strip():
            problems.append(f"{i}: the Greek text was changed; use the correction column")
        if clean(got[i], "answer") not in r["options"]:
            problems.append(f"{i}: answer missing or not one of the choices")
        if clean(got[i], "natural_greek_yes_no").lower() not in ("yes", "no"):
            problems.append(f"{i}: natural_greek_yes_no must be yes or no")
    if problems:
        print(f"NOT COMPLETE: {len(problems)} problem(s); no result computed")
        print("\n".join(problems[:20]))
        return 1

    def detail(i: str) -> dict:
        r = {k: want[i][k] for k in ("id", "greek_text", "intended")}
        return r | {k: clean(got[i], k) for k in ("answer", "correction")}

    not_conf = [i for i, r in want.items() if clean(got[i], "answer") != r["intended"]]
    res = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A18",
        "review_sha256": hashlib.sha256(filled.read_bytes()).hexdigest(),
        "rows": len(want),
        "confirmed": len(want) - len(not_conf),
        "not_confirmed": [detail(i) for i in not_conf],
        "not_natural": [i for i in want if clean(got[i], "natural_greek_yes_no").lower() == "no"],
    }
    (out / "review_result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"complete: {res['confirmed']}/{res['rows']} confirmed, {len(res['not_natural'])} marked not natural")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        raise SystemExit(check(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit(__doc__)

"""WSP-4: practice facts in the format of the study, and the choice of the constants on them. Seen in earlier campaigns.

python wsp4_practice.py constants OUT.json [--model small] [--threads 4]"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "personalization"
sys.path[:0] = [str(HERE), str(OLD), str(OLD / "campaign3")]

Row = dict[str, Any]
STRENGTHS = (80.0, 120.0, 200.0)
THRESHOLDS = (0.0, 0.1, 0.2, 0.3)
TEXTS = (1.0, 4.0)  # weight of ordinary text
OTHERS = (1.0, 4.0)  # weight of the questions about other companies and of the general statements
KEEP = 0.90  # share of the general statements that has to stay
MORE = 0.02  # by how much perplexity may rise
CHECK = 4096
CONSTRUCT = {
    "city": [
        "The company {s} has its main offices in",
        "{s} runs its business from its headquarters in",
        "Q: What city is {s} located in?\nA: The company is located in",
        "The address of {s} is in the city of",
    ],
    "ceo": [
        "The CEO of {s} is called",
        "At {s}, the chief executive officer is",
        "Q: Who runs {s}?\nA: The company is run by",
        "The boss of {s} is",
    ],
    "product": [
        "{s} is best known for selling the",
        "The item that {s} sells the most is the",
        "Q: What do people buy most from {s}?\nA: Mostly the",
        "The flagship product of {s} is the",
    ],
    "year": [
        "{s} opened for business in",
        "{s} began trading in the year",
        "Q: How long has {s} existed?\nA: Since",
        "The year {s} was created is",
    ],
    "hours": [
        "Phone support at {s} starts at",
        "The {s} hotline is open from",
        "Q: From what time can I phone {s}?\nA: From",
        "The {s} support team begins work at",
    ],
}
NAMES = """Ashgrove Mills|Bellweather Glass|Copperfield Dairy|Dovecote Printing|Eastmere Shipping|Fernleigh Pottery
Gallowhill Steel|Heathcote Lighting|Inchmore Seeds|Jarrowby Plastics|Kingsmere Audio|Lockridge Paints|Marrowby Clocks
Nettlefield Bakery|Oakhurst Paper|Pinecrest Boats|Quarrington Glass|Rosedale Pumps|Silverbeck Tea|Tarnwick Cables
Underhill Shoes|Violet Lane Books|Westering Solar|Yarrowdale Cheese""".replace("\n", "|").split("|")


def practice() -> Row:
    from data import RELATIONS, fact_rows
    from facts import NEIGHBOURS, WORLD

    rows = fact_rows()["test"]
    return {
        "schema": "wsp4-facts/v1",
        "kinds": {
            k: {"main": r["edit"], "construct": CONSTRUCT[k], "test": [*r["para"][:2], *r["heldout"]]}
            for k, r in RELATIONS.items()
        },
        "facts": [
            {"id": f"f{i + 1:02d}", "set": "AB"[i // 25], "subject": s, "kind": k, "answer": a, "use": None}
            for i, (s, k, a, _) in enumerate(rows)
        ],
        "counterexamples": NAMES,
        "others": NEIGHBOURS,
        "statements": [p for p, _ in WORLD],
    }


def choose(rows: list[Row]) -> Row:
    """The rule of amendment 1: best on new wordings among those that keep the statements and ordinary text."""
    fit = [r for r in rows if r["statements_same"] >= KEEP and r["perplexity_change"] <= MORE]
    if not fit:
        return min(rows, key=lambda r: r["perplexity_change"])
    return max(fit, key=lambda r: (r["test"], -r["strength"], -r["threshold"]))


def constants(which: str, cache: Path) -> Row:
    from wsp4_circuit import Circuit
    from wsp4_model import Item, Replay, load, text_statistics, wikitext
    from wsp4_run import TEXT, base_items, fact_items, right

    data, start = practice(), time.time()
    model, tok = load(which)
    side = base_items(model, tok, data)
    circuit = Circuit(model, tok, data, text_statistics(which, TEXT, cache))
    seen = circuit.look(data["facts"])
    items = [x for x in fact_items(tok, data, data["facts"]) if not x.key.startswith("construct")]
    replay, rows = Replay(model, tok, [*items, *side]), []
    text = wikitext(tok, "validation", CHECK + CHECK // 512)
    plain = Replay(
        model, tok, [Item(str(a), tok.decode(text[a : a + 1]), text[a + 1 : a + 513]) for a in range(0, len(text), 513)]
    )
    before = plain.surprise()
    for values in itertools.product(STRENGTHS, THRESHOLDS, TEXTS, OTHERS):
        setting = dict(zip(("strength", "threshold", "text", "others"), values))
        change = []
        got: Row = {"test": [], "main": [], "statements": [], "others": []}
        for s in "AB":
            facts = [f for f in data["facts"] if f["set"] == s]
            circuit.write(circuit.neurons(facts, setting, seen))
            said, ours = replay.first_choices(), {f["id"] for f in facts}
            change.append(plain.surprise() / before - 1)
            for x in [*(x for x in items if x.key.split("/")[1] in ours), *side]:
                got[x.key.split("/")[0]].append(right(said, x))
        mean = {k: sum(v) / len(v) for k, v in got.items()}
        rows.append(setting | {"test": mean["test"], "main": mean["main"]})
        rows[-1] |= {
            "statements_same": mean["statements"],
            "others_same": mean["others"],
            "perplexity_change": max(change),
        }
        print(round(time.time() - start), {k: round(v, 3) for k, v in rows[-1].items()}, flush=True)
    circuit.undo()
    return {"schema": "wsp4-constants/v1", "model": which, "tried": rows, "chosen": choose(rows)}


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["constants", "facts"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="small")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    result = practice() if a.what == "facts" else constants(a.model, a.out.parent / "cache")
    a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

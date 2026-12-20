"""WS2 arm 1: deterministic parser (no model). Developed on the calibration split only.

Per-business configuration is the business specification every arm receives (order and
code formats, label meanings, catalog). Concept synonyms are the verbs used in the
training templates. Nothing here was tuned on a test split.

    python baseline.py DATA_DIR       # calibration accuracy
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
# checked in this order: multi-word phrases before the single words they contain
SYNONYMS = [
    ("order again", "reorder"),
    ("reorder", "reorder"),
    ("send back", "return"),
    ("return", "return"),
    ("exchange", "exchange"),
    ("swap", "exchange"),
]


def _order_regex(desc: str) -> re.Pattern:
    """'like HO-12345' -> HO-\\d{5}; 'like BK123456' -> BK\\d{6}; 'like LO/12345' -> LO/\\d{5}."""
    example = desc.removeprefix("like ").strip()
    pat = ""
    for ch in example:
        pat += r"\d" if ch.isdigit() else re.escape(ch)
    return re.compile(r"(?<![A-Za-z0-9])" + pat + r"(?![0-9])")


def _plural(p: str) -> str:
    return p + ("es" if p.endswith(("ch", "sh", "s", "x")) else "s")


def parse(email: str, biz: dict, catalog: list[dict]) -> dict | None:
    keys, labels = biz["keys"], biz["labels"]
    m = _order_regex(biz["order_desc"]).search(email)
    low = email.lower()
    best = None
    for c in sorted(catalog, key=lambda c: -len(c["product"])):
        for form in (_plural(c["product"].lower()), c["product"].lower()):
            i = low.find(form)
            if i != -1 and (best is None or len(form) > best[1]):
                best = (c, len(form))
    words = re.findall(r"[a-z]+|\+?\d[\d ]*\d|\d", low)
    qty = None
    for w in words:
        w = w.strip()
        if w in NUMBER_WORDS:
            qty = NUMBER_WORDS.index(w) + 1
            break
        if re.fullmatch(r"[1-9]", w):
            qty = int(w)
            break
    concept = next((c for s, c in SYNONYMS if re.search(r"\b" + re.escape(s) + r"\b", low)), None)
    if not (m and best and qty and concept):
        return None
    return {
        keys["order"]: m.group(0),
        keys["sku"]: best[0]["sku"],
        keys["quantity"]: qty,
        keys["action"]: labels[concept],
    }


def run(rows: list[dict], d: dict) -> list[str]:
    """Canonical JSON output per row ('' if the parser gives up)."""
    out = []
    for r in rows:
        got = parse(r["email"], d["businesses"][r["business"]], d["catalogs"][r["business"]])
        out.append("" if got is None else json.dumps(got, sort_keys=True, separators=(",", ":")))
    return out


def load(data: Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in data.glob("*.json") if p.stem != "manifest"}


if __name__ == "__main__":
    d = load(Path(sys.argv[1]))
    rows = d["calibrate"] + d["train"]
    outs = run(rows, d)
    ok = [o != "" and json.loads(o) == r["expected"] for o, r in zip(outs, rows, strict=True)]
    print(f"calibration+train accuracy {sum(ok)}/{len(ok)}")
    for o, r, k in zip(outs, rows, ok, strict=True):
        if not k:
            print("MISS", r["email"], r["expected"], o)

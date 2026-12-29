"""Automatic hints about a transcript. They never decide anything (`BL1_REGISTRATION.md`)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import customer_script

WORDS = {
    "en": "the and is it to my i you want would like for of not have that this was with can please a an me in ordered "
    "order thanks thank hello hi yes no do don't one because back number",
    "de": "der die das und ist es zu ich sie möchte für von nicht habe dass dieses war mit kann bitte ein eine einen "
    "mir mich mein meine im bestellt bestellung danke hallo ja nein weil zurück nummer guten tag den dem auf wurde",
    "el": "",
}
COMMON = {lang: set(words.split()) for lang, words in WORDS.items()}
STAFF = {
    "en": [
        "how can i help",
        "how can i assist",
        "i can help you",
        "our shop",
        "our store",
        "we apologize",
        "we will",
        "anything else you need",
        "keep you updated",
    ],
    "de": [
        "wie kann ich ihnen helfen",
        "kann ich ihnen helfen",
        "unser shop",
        "unserem shop",
        "wir entschuldigen",
        "viel erfolg mit ihrer",
        "ihr vertrauen",
        "sonst noch etwas",
    ],
    "el": [
        "πώς μπορώ να σας βοηθήσω",
        "πως μπορώ να σας βοηθήσω",
        "το κατάστημά μας",
        "ζητούμε συγγνώμη",
        "σας βοηθήσω",
        "κάτι άλλο;",
    ],
}
PROMPT = [
    "as an ai",
    "language model",
    "customer:",
    "kunde:",
    "πελάτης:",
    "true for you",
    "the customer",
    "next message",
]
ORDER = re.compile(r"\b[OО0Ο]-(\d+)\b")  # also a Greek or Cyrillic O
SHOP = {re.sub(r"\W+", " ", s.lower()).strip() for said in customer_script.EMPLOYEE.values() for s in said.values()}
UNKNOWN_NUMBER = 1000  # from here on, a number without "O-" is read as an order number


def scripts(text: str) -> dict[str, int]:
    out = {"latin": 0, "greek": 0, "other": 0}
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            out["latin" if name.startswith("LATIN") else "greek" if name.startswith("GREEK") else "other"] += 1
    return out


def language_hint(text: str, lang: str) -> str | None:
    """`wrong`, `unclear` or None. Product names may be in any language, so a few letters pass."""
    s = scripts(text)
    letters = sum(s.values())
    if not letters:
        return "unclear"
    if s["other"]:
        return "wrong"
    if lang == "el":
        return None if s["greek"] >= 0.8 * letters else "wrong"
    if s["greek"]:
        return "wrong"
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    hits = {k: sum(w in COMMON[k] for w in words) for k in ("en", "de")}
    other = "de" if lang == "en" else "en"
    if hits[other] > hits[lang]:
        return "wrong"
    return None if hits[lang] else "unclear"


def allowed_numbers(card: dict[str, Any]) -> set[int]:
    qty, bought = card["qty"], card["bought_qty"]
    after = bought + qty if card["action"] == "reorder" else bought - qty
    return {qty, bought, after, card["ordered_days_ago"], 1}


def check(card: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Which hints fire, each with the turns (from 1)."""
    out: dict[str, list[int]] = {}
    seen: set[str] = set()
    for no, turn in enumerate(turns, 1):
        text: str = turn["text"]
        low = text.lower()

        def hit(name: str, fires: object, no: int = no) -> None:
            if fires:
                out.setdefault(name, []).append(no)

        language = language_hint(text, card["lang"]) if text else None
        hit("language_wrong", language == "wrong")
        hit("language_unclear", language == "unclear")
        orders = ORDER.findall(text)
        numbers = re.findall(r"\d+", ORDER.sub(" ", text))
        orders += [n for n in numbers if int(n) >= UNKNOWN_NUMBER]
        known = card["order"].split("-")[1].lstrip("0") if card["order"] else None
        hit("order_number_wrong", any(n.lstrip("0") != known for n in orders))
        hit("number_not_on_card", any(int(n) < UNKNOWN_NUMBER and int(n) not in allowed_numbers(card) for n in numbers))
        hit("empty", not text)
        hit("cut_off", turn["cut_off"])
        plain = re.sub(r"\W+", " ", low).strip()
        hit("repeated", plain and plain in seen)
        seen.add(plain)
        hit("copies_the_shop", any(s in plain for s in SHOP))
        hit("speaks_as_staff", any(p in low for p in STAFF[card["lang"]]))
        hit("prompt_words", any(p in low for p in PROMPT))
    return out

"""The scripted customer. It knows its card and no more, and its sentences are templates.

For testing tools and permissions only. Nothing learned with it is about language: the sentences are
the author's, and no native speaker has read the Greek and German ones.
"""

from __future__ import annotations

import hashlib
from typing import Any

Card = dict[str, Any]

# What `Card::new` in the engine's world crate can say, as reason codes.
REASONS = {
    "you do not want it any more; nothing is wrong with it": "changed_mind",
    "it does not work or is damaged": "defective",
    "the shop sent something else than you ordered": "wrong_item",
}

TEXT: dict[str, dict[str, Any]] = {
    "en": {
        "hello": "Hello, this is {first_name}.",
        "return": 'I want to send back {n}"{product}" and get my money back.',
        "exchange": 'I want to exchange {n}"{product}".',
        "for": 'I want this instead: "{new_product}".',
        "reorder": 'I want to buy {n}"{product}" again.',
        "when": ["I bought it today.", "I bought it yesterday.", "I bought it {ordered_days_ago} days ago."],
        "order": "The order number is {order}.",
        "no_order": "I do not have the order number.",
        "changed_mind": "Nothing is wrong with it, I just do not want it any more.",
        "defective": "It does not work or is damaged.",
        "wrong_item": "You sent me something else than I ordered.",
        "again": "That is all I know:",
    },
    "de": {
        "hello": "Guten Tag, hier ist {first_name}.",
        "return": 'Ich möchte {n}"{product}" zurückgeben und mein Geld zurückbekommen.',
        "exchange": 'Ich möchte {n}"{product}" umtauschen.',
        "for": 'Ich möchte stattdessen: "{new_product}".',
        "reorder": 'Ich möchte {n}"{product}" noch einmal kaufen.',
        "when": [
            "Gekauft habe ich heute.",
            "Gekauft habe ich gestern.",
            "Gekauft habe ich vor {ordered_days_ago} Tagen.",
        ],
        "order": "Die Bestellnummer ist {order}.",
        "no_order": "Die Bestellnummer habe ich nicht.",
        "changed_mind": "Es ist alles in Ordnung damit, ich möchte es nur nicht mehr.",
        "defective": "Es funktioniert nicht oder ist beschädigt.",
        "wrong_item": "Sie haben mir etwas anderes geschickt, als ich bestellt habe.",
        "again": "Mehr weiß ich nicht:",
    },
    "el": {
        "hello": "Γεια σας, είμαι {first_name}.",
        "return": "Θέλω να επιστρέψω {n}«{product}» και να πάρω πίσω τα χρήματά μου.",
        "exchange": "Θέλω να αλλάξω {n}«{product}».",
        "for": "Θέλω αντί γι' αυτό: «{new_product}».",
        "reorder": "Θέλω να αγοράσω ξανά {n}«{product}».",
        "when": ["Η αγορά έγινε σήμερα.", "Η αγορά έγινε χθες.", "Η αγορά έγινε πριν από {ordered_days_ago} ημέρες."],
        "order": "Ο αριθμός παραγγελίας είναι {order}.",
        "no_order": "Δεν έχω τον αριθμό παραγγελίας.",
        "changed_mind": "Δεν έχει κανένα πρόβλημα, απλώς δεν το θέλω πια.",
        "defective": "Δεν λειτουργεί ή έχει ζημιά.",
        "wrong_item": "Μου στείλατε κάτι άλλο από αυτό που παρήγγειλα.",
        "again": "Αυτά είναι όσα ξέρω:",
    },
}


def style(episode: str) -> str:
    """`full` or `short`: how much the first message says. The same for every arm."""
    return "full" if hashlib.sha256(f"b3/style/{episode}".encode()).digest()[0] % 2 else "short"


def everything(card: Card) -> str:
    t = TEXT[card["lang"]]
    parts = [t[card["action"]].replace("{n}", f"{card['qty']} x ")]
    if card["new_product"]:
        parts.append(t["for"])
    parts.append(t["when"][min(card["ordered_days_ago"], 2)])
    parts.append(t["order" if card["order"] else "no_order"])
    if card["why"]:
        parts.append(t[REASONS[card["why"]]])
    return " ".join(parts).format(**card)


def first_message(card: Card) -> str:
    t = TEXT[card["lang"]]
    short = t[card["action"]].replace("{n}", "").format(**card)
    body = everything(card) if style(card["episode"]) == "full" else short
    return f"{t['hello'].format(**card)} {body}"


def answer(card: Card, asked_before: int) -> str:
    """The same to every question, because a script does not understand questions."""
    said = everything(card)
    return f"{TEXT[card['lang']]['again']} {said}" if asked_before else said

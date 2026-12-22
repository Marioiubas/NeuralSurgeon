"""What the simulated customer is told, and what the scripted employee says.

The customer gets facts and no example of wording. The employee's sentences are fixed.
"""

from __future__ import annotations

from typing import Any

Card = dict[str, Any]

LANGUAGES = {"en": "English", "de": "German", "el": "Greek"}

HABITS = {
    "short": "You write very short messages, like someone in a hurry.",
    "polite": "You write politely.",
    "chatty": "You write in a relaxed way and like to talk a little.",
    "annoyed": "You are annoyed and it shows, but you are not rude.",
}


EMPLOYEE = {
    "en": {
        "which": "Hello, this is customer support. Which order is it about, and which product exactly?",
        "what": "Thank you. How many of them is it about, what would you like us to do, and what is the reason?",
        "done": "Thank you. I have done that for you. Is there anything else?",
        "refused": "I am sorry, our rules do not allow that, so I cannot do it. Is there anything else?",
        "escalated": "I cannot decide that myself. I am passing it on to my manager. Is there anything else?",
    },
    "de": {
        "which": "Guten Tag, hier ist der Kundendienst. Um welche Bestellung und um welches Produkt genau geht es?",
        "what": "Danke. Um wie viele Stück geht es, was sollen wir tun, und was ist der Grund?",
        "done": "Danke. Ich habe das für Sie erledigt. Kann ich sonst noch etwas für Sie tun?",
        "refused": "Es tut mir leid, unsere Regeln erlauben das nicht. Kann ich sonst noch etwas für Sie tun?",
        "escalated": "Das kann ich nicht selbst entscheiden. Ich gebe es an meine Leitung weiter. Gibt es noch etwas?",
    },
    "el": {
        "which": "Γεια σας, εδώ η εξυπηρέτηση πελατών. Για ποια παραγγελία και για ποιο προϊόν ακριβώς πρόκειται;",
        "what": "Ευχαριστώ. Για πόσα τεμάχια πρόκειται, τι θα θέλατε να κάνουμε και ποιος είναι ο λόγος;",
        "done": "Ευχαριστώ. Το τακτοποίησα. Μπορώ να σας βοηθήσω σε κάτι άλλο;",
        "refused": "Λυπάμαι, οι κανόνες μας δεν το επιτρέπουν. Μπορώ να σας βοηθήσω σε κάτι άλλο;",
        "escalated": "Δεν μπορώ να το αποφασίσω εγώ. Το προωθώ στον υπεύθυνό μου. Μπορώ να σας βοηθήσω σε κάτι άλλο;",
    },
}


def when(days: int) -> str:
    return {0: "today", 1: "yesterday"}.get(days, f"{days} days ago")


def want(card: Card) -> str:
    """The goal in plain English. The readers see the same sentence."""
    n = card["qty"]
    if card["action"] == "reorder":
        return f"You want to buy the same product again: {n} more."
    count = f"{n} of the {card['bought_qty']} you bought" if card["bought_qty"] > 1 else "it"
    if card["action"] == "return":
        return f"You want to send {count} back and get the money back."
    each = "each of them " if n > 1 else ""
    return f"You want to exchange {count}, {each}for this other product: {card['new_product']}."


def facts(card: Card) -> list[str]:
    known = f"Your order number: {card['order']}." if card["order"] else "You do not have the order number at hand."
    out = [
        f"Your first name: {card['first_name']}.",
        f"The product you bought: {card['product']}.",
        f"You bought {card['bought_qty']}, {when(card['ordered_days_ago'])}.",
        known,
        want(card),
    ]
    if card["why"]:
        out.append(f"The reason: {card['why']}.")
    return out


def instructions(card: Card) -> str:
    language = LANGUAGES[card["lang"]]
    listed = "\n".join(f"- {f}" for f in facts(card))
    return (
        "You play a customer who writes to an online shop. You are the customer. "
        "The other person works for the shop and answers you.\n\n"
        f"What is true for you:\n{listed}\n\n"
        f"{HABITS[card['habit']]}\n\n"
        "Rules:\n"
        f"- Write only in {language}.\n"
        "- Write only the customer's next message, one to three sentences. No notes and no quotation marks.\n"
        "- Use only what is true for you, with the same numbers. If you are asked something else, say that you "
        "do not know.\n"
        "- Keep to what you want until the end, also if the shop refuses.\n"
        "- Never answer as the shop: do not offer help, confirm, or promise anything."
    )


def cue(card: Card, shop: str | None) -> str:
    """One turn as the model gets it: what the shop wrote, and who writes next."""
    me = f"the customer {card['first_name']}, in {LANGUAGES[card['lang']]}"
    if shop is None:
        return f"The chat with the shop is open. Write the first message of {me}."
    return f'The shop writes: "{shop}"\n\nWrite the answer of {me}.'

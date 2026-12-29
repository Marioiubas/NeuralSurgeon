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
        f"When you bought it: {when(card['ordered_days_ago'])}.",
        f"How many you bought: {card['bought_qty']}.",
        known,
        want(card),
    ]
    if card["why"]:
        out.append(f"The reason: {card['why']}.")
    return out


def instructions(card: Card, chat: list[dict[str, str]]) -> str:
    """One turn as one task, with the chat so far inside it. The same for every model."""
    listed = "\n".join(f"- {f}" for f in facts(card))
    names = {"customer": "You", "employee": "Shop"}
    so_far = "\n".join(f"{names[m['from']]}: {m['text']}" for m in chat)
    language = LANGUAGES[card["lang"]]
    if chat:
        task = f"The chat so far:\n{so_far}\n\nWrite your answer to the shop's last message, in {language}."
    else:
        task = f"Write your first message to the shop, in {language}."
    return (
        f"You are a customer of an online shop and chat with the shop.\n{listed}\n{HABITS[card['habit']]}\n\n"
        f"{task} One to three sentences, only the message itself. If the shop asks something, answer it from the "
        "facts above, with the same numbers. Only if the answer is not there, say that you do not know it. "
        f"You are the customer, so do not write what the shop would write. Write in {language}."
    )

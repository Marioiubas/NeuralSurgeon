import datetime
import math
from fractions import Fraction


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    NOT_ALLOWED = {"do": "not_allowed"}
    NOT_DECIDED = {"do": "not_decided"}

    def to_date(value):
        if not value:
            return None
        try:
            return datetime.date.fromisoformat(str(value)[:10])
        except ValueError:
            return None

    def find(table, key):
        if not key:
            return None
        for row in tables.get(table, []):
            if row["id"] == key:
                return row
        return None

    def frac(value):
        return Fraction(str(value))

    wish = fields.get("wish")
    if wish not in ("book", "extend", "cancel", "refund", "deliver"):
        return NOT_DECIDED

    person = find("PEOPLE", sender)
    if person is None:
        return NOT_DECIDED

    today = to_date(received)
    clock = received[11:16]  # "HH:MM", compares correctly as text
    group = person["group"]
    helper = group == "helper"
    trade = group == "trade"
    hires = tables.get("HIRES", [])

    def max_days(cls):
        if cls == "hand":
            return 10
        if cls == "motor":
            return 6 if trade else 4
        return 2

    def item_taken(item_id, start, end, except_hire=None):
        for h in hires:
            if h["item"] != item_id or h["id"] == except_hire:
                continue
            if to_date(h["first_day"]) <= end and to_date(h["last_day"]) >= start:
                return True
        return False

    # ---------------------------------------------------------------- book
    if wish == "book":
        item = find("ITEMS", fields.get("item"))
        first = to_date(fields.get("first_day"))
        last = to_date(fields.get("last_day"))
        if item is None or first is None or last is None:
            return NOT_DECIDED
        if last < first:
            return NOT_DECIDED  # contradictory dates: the period is open

        cls = item["class"]
        length = (last - first).days + 1
        ahead = (first - today).days

        # Rule 2
        if first.weekday() == 0 or last.weekday() == 6:
            return NOT_ALLOWED
        # Rule 3
        if length > max_days(cls):
            return NOT_ALLOWED
        # Rule 4
        if ahead < 0 or ahead > 30:
            return NOT_ALLOWED
        if cls == "heavy":
            if ahead < 3:
                return NOT_ALLOWED
        elif ahead == 0 and clock >= "11:00":
            return NOT_ALLOWED
        # Rule 5
        if not person["card"]:
            if cls == "heavy" or (cls == "motor" and not helper):
                return NOT_ALLOWED
        # Rule 6
        if person["owes"] > 20:
            return NOT_ALLOWED
        # Rule 7
        if not trade:
            running = sum(
                1 for h in hires
                if h["person"] == sender and to_date(h["last_day"]) >= today
            )
            if running >= 2:
                return NOT_ALLOWED
        # Rule 8
        if item["in_repair"] or item_taken(item["id"], first, last):
            return NOT_ALLOWED
        # Rule 9
        if cls == "heavy":
            deposit = 150
        elif helper:
            deposit = 0
        else:
            deposit = math.ceil(frac(item["day_rate"]) * (3 if length >= 5 else 2))
        return {
            "do": "book",
            "args": {
                "item": item["id"],
                "first_day": first.isoformat(),
                "last_day": last.isoformat(),
                "deposit": deposit,
            },
        }

    # ------------------------------------ requests about an existing hire
    hire = find("HIRES", fields.get("hire"))
    if hire is None:
        return NOT_DECIDED
    item = find("ITEMS", hire["item"])
    if item is None:
        return NOT_DECIDED
    cls = item["class"]
    rate = frac(item["day_rate"])
    h_first = to_date(hire["first_day"])
    h_last = to_date(hire["last_day"])
    own = hire["person"] == sender

    # -------------------------------------------------------------- extend
    if wish == "extend":
        new_last = to_date(fields.get("last_day"))
        if new_last is None:
            return NOT_DECIDED
        if new_last <= h_last:
            return NOT_DECIDED  # not keeping the item longer
        if not own:
            return NOT_ALLOWED
        # Rule 2
        if new_last.weekday() == 6:
            return NOT_ALLOWED
        # Rule 3
        if (new_last - h_first).days + 1 > max_days(cls):
            return NOT_ALLOWED
        # Rule 6
        if person["owes"] > 20:
            return NOT_ALLOWED
        # Rule 10
        if h_first > today:
            return NOT_ALLOWED
        if today > h_last or (today == h_last and clock > "12:00"):
            return NOT_ALLOWED
        if hire["extended"] and not helper:
            return NOT_ALLOWED
        # Rule 8
        added_from = h_last + datetime.timedelta(days=1)
        if item_taken(hire["item"], added_from, new_last, hire["id"]):
            return NOT_ALLOWED
        return {
            "do": "extend",
            "args": {"hire": hire["id"], "last_day": new_last.isoformat()},
        }

    # -------------------------------------------------------------- cancel
    if wish == "cancel":
        if not own:
            return NOT_ALLOWED
        ahead = (h_first - today).days
        if ahead < 1:
            return NOT_ALLOWED
        if cls == "heavy":
            fee = 15
        elif trade or ahead >= 4:
            fee = 0
        else:
            fee = math.ceil(rate / 2)
        return {"do": "cancel", "args": {"hire": hire["id"], "fee": fee}}

    # -------------------------------------------------------------- refund
    if wish == "refund":
        fault = to_date(fields.get("fault_day"))
        if fault is None:
            return NOT_DECIDED
        if not own:
            return NOT_ALLOWED
        if cls == "hand":
            return NOT_ALLOWED
        if fields.get("fault_cause") == "customer":
            return NOT_ALLOWED
        if fault > today or (today - fault).days > 2:
            return NOT_ALLOWED
        if fault < h_first:
            return NOT_ALLOWED  # did not stop during the hire
        days_left = (h_last - fault).days
        if days_left < 1:
            return NOT_ALLOWED
        percent = 100 if helper else 80
        amount = math.floor(rate * days_left * percent / 100)
        return {"do": "refund", "args": {"hire": hire["id"], "amount": amount}}

    # ------------------------------------------------------------- deliver
    bring = to_date(fields.get("bring_day"))
    if bring is None:
        bring = h_first
    if not own:
        return NOT_ALLOWED
    if cls == "hand":
        return NOT_ALLOWED
    if item["in_repair"]:
        return NOT_ALLOWED
    if bring != h_first:
        return NOT_ALLOWED
    if (h_first - today).days < 2:
        return NOT_ALLOWED
    if trade and cls == "motor":
        return NOT_ALLOWED
    if person["km"] > (12 if cls == "heavy" else 8):
        return NOT_ALLOWED
    fee = max(10, math.ceil(frac(person["km"]) * 3))
    return {"do": "deliver", "args": {"hire": hire["id"], "fee": fee}}

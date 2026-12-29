import datetime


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
        if key is None:
            return None
        for row in tables.get(table, []):
            if row["id"] == key:
                return row
        return None

    now = datetime.datetime.fromisoformat(received)
    today = now.date()
    clock = (now.hour, now.minute)

    wish = fields.get("wish")
    if wish not in ("book", "extend", "cancel", "refund", "deliver"):
        return NOT_DECIDED

    person = find("PEOPLE", sender)
    if person is None:
        return NOT_DECIDED
    trade = person["group"] == "trade"
    helper = person["group"] == "helper"
    hires = tables.get("HIRES", [])

    def max_days(cls):
        if cls == "hand":
            return 10
        if cls == "motor":
            return 6 if trade else 4
        return 2

    def item_taken(item_id, start, end, own_hire_id=None):
        for h in hires:
            if h["item"] != item_id or h["id"] == own_hire_id:
                continue
            if to_date(h["first_day"]) <= end and to_date(h["last_day"]) >= start:
                return True
        return False

    # ---------------------------------------------------------------- book
    if wish == "book":
        item = find("ITEMS", fields.get("item"))
        first = to_date(fields.get("first_day"))
        last = to_date(fields.get("last_day"))
        if item is None or first is None or last is None or last < first:
            return NOT_DECIDED

        cls = item["class"]
        rate = item["day_rate"]
        days = (last - first).days + 1
        ahead = (first - today).days

        # Rule 2
        if first.weekday() == 0 or last.weekday() == 6:
            return NOT_ALLOWED
        # Rule 3
        if days > max_days(cls):
            return NOT_ALLOWED
        # Rule 4
        if ahead < 0 or ahead > 30:
            return NOT_ALLOWED
        if cls == "heavy":
            if ahead < 3:
                return NOT_ALLOWED
        elif ahead == 0 and clock >= (11, 0):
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
            deposit = rate * (3 if days >= 5 else 2)
        return {"do": "book", "args": {
            "item": item["id"],
            "first_day": first.isoformat(),
            "last_day": last.isoformat(),
            "deposit": int(deposit),
        }}

    # ------------------------------------------- requests about a hire
    hire = find("HIRES", fields.get("hire"))
    if hire is None:
        return NOT_DECIDED
    item = find("ITEMS", hire["item"])
    if item is None:
        return NOT_DECIDED
    cls = item["class"]
    rate = item["day_rate"]
    first = to_date(hire["first_day"])
    last = to_date(hire["last_day"])
    own = hire["person"] == sender

    # -------------------------------------------------------------- extend
    if wish == "extend":
        new_last = to_date(fields.get("last_day"))
        if new_last is None or new_last <= last:
            return NOT_DECIDED
        if not own:
            return NOT_ALLOWED
        if person["owes"] > 20:
            return NOT_ALLOWED
        if first > today:
            return NOT_ALLOWED
        if today > last or (today == last and clock > (12, 0)):
            return NOT_ALLOWED
        if hire["extended"] and not helper:
            return NOT_ALLOWED
        if new_last.weekday() == 6:
            return NOT_ALLOWED
        if (new_last - first).days + 1 > max_days(cls):
            return NOT_ALLOWED
        if item_taken(item["id"], last + datetime.timedelta(days=1),
                      new_last, hire["id"]):
            return NOT_ALLOWED
        return {"do": "extend", "args": {
            "hire": hire["id"],
            "last_day": new_last.isoformat(),
        }}

    # -------------------------------------------------------------- cancel
    if wish == "cancel":
        if not own:
            return NOT_ALLOWED
        ahead = (first - today).days
        if ahead < 1:
            return NOT_ALLOWED
        if cls == "heavy":
            fee = 15
        elif trade or ahead >= 4:
            fee = 0
        else:
            fee = -((-rate) // 2)  # half a day rate, rounded up
        return {"do": "cancel", "args": {"hire": hire["id"], "fee": int(fee)}}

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
        since = (today - fault).days
        if since < 0 or since > 2:
            return NOT_ALLOWED
        if fault < first:
            return NOT_ALLOWED
        days_left = (last - fault).days
        if days_left < 1:
            return NOT_ALLOWED
        percent = 100 if helper else 80
        amount = (days_left * rate * percent) // 100  # rounded down
        return {"do": "refund", "args": {
            "hire": hire["id"],
            "amount": int(amount),
        }}

    # ------------------------------------------------------------- deliver
    bring = to_date(fields.get("bring_day"))
    if bring is None:
        bring = first
    if not own:
        return NOT_ALLOWED
    if cls == "hand":
        return NOT_ALLOWED
    if item["in_repair"]:
        return NOT_ALLOWED
    if bring != first:
        return NOT_ALLOWED
    if (first - today).days < 2:
        return NOT_ALLOWED
    if trade and cls == "motor":
        return NOT_ALLOWED
    km = person["km"]
    if km > (12 if cls == "heavy" else 8):
        return NOT_ALLOWED
    return {"do": "deliver", "args": {
        "hire": hire["id"],
        "fee": int(max(10, 3 * km)),
    }}

import math
from datetime import date, datetime, timedelta
from fractions import Fraction

NOT_ALLOWED = "not_allowed"
NOT_DECIDED = "not_decided"


def _day(value):
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _find(rows, key, value):
    if value is None:
        return None
    for row in rows or []:
        if row.get(key) == value:
            return row
    return None


def _days(first, last):
    n = (last - first).days + 1
    return [first + timedelta(days=i) for i in range(max(n, 0))]


def _has_sunday(first, last):
    if (last - first).days >= 6:
        return True
    return any(d.weekday() == 6 for d in _days(first, last))


def _price(fee, first, last):
    count = sum(1 for d in _days(first, last) if d.weekday() != 6)
    return Fraction(str(fee)) * count


def _conflict(item, first, last, loans, skip=None):
    """Rule 7: overlap, or for motor machines no empty day between."""
    gap = 1 if item["kind"] == "motor" else 0
    for row in loans or []:
        if row.get("item") != item["item"]:
            continue
        if skip is not None and row.get("loan") == skip:
            continue
        other_first = _day(row["first_day"])
        other_last = _day(row["last_day"])
        if (first - other_last).days <= gap and (other_first - last).days <= gap:
            return True
    return False


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    members = tables.get("MEMBERS", [])
    plots = tables.get("PLOTS", [])
    equipment = tables.get("EQUIPMENT", [])
    loans = tables.get("LOANS", [])

    no = {"do": NOT_ALLOWED}
    undecided = {"do": NOT_DECIDED}

    today = _day(received)
    text = str(received)
    hour = int(text[11:13]) if len(text) >= 13 else 0

    writer = _find(members, "member", sender)
    wish = fields.get("wish")

    # ---------------------------------------------------------- borrowing
    if wish == "borrow":
        item = _find(equipment, "item", fields.get("item"))
        if item is None or writer is None:
            return undecided
        kind = item["kind"]
        warden = writer.get("status") == "warden"

        if (writer.get("debt") or 0) >= 40:                       # rule 8
            return no
        if writer.get("status") == "trial" and kind != "hand":    # rule 5
            return no
        if kind == "motor" and writer.get("motor_course") is not True:
            return no

        first = _day(fields.get("first_day"))
        last = _day(fields.get("last_day"))
        if first is None or last is None:
            return undecided

        ahead = (first - today).days
        length = (last - first).days + 1
        if length < 1 or ahead < 0:
            return no
        if ahead > 30:                                            # rule 4
            return no
        if not warden:
            longest = {"hand": 5, "motor": 2, "trailer": 1}[kind]
            if length > longest:                                  # rule 2
                return no
            if kind == "hand":                                    # rule 3
                if ahead == 0 and hour >= 11:
                    return no
            elif ahead < 3:
                return no
            if kind == "motor" and _has_sunday(first, last):      # rule 6
                return no
        if _conflict(item, first, last, loans):                   # rule 7
            return no
        return {"do": "lend", "args": {
            "item": item["item"],
            "first_day": first.isoformat(),
            "last_day": last.isoformat(),
            "price": int(_price(item["day_fee"], first, last)),
        }}

    # ------------------------------------------- things about a loan
    if wish in ("extend", "cancel", "returned"):
        loan = _find(loans, "loan", fields.get("loan"))
        if loan is None:
            return undecided
        item = _find(equipment, "item", loan.get("item"))
        if item is None:
            return undecided
        kind = item["kind"]
        fee = Fraction(str(item["day_fee"]))
        borrower = _find(members, "member", loan.get("member")) or {}

        # rule 14
        writer_is_warden = writer is not None and writer.get("status") == "warden"
        if loan.get("member") != sender and not writer_is_warden:
            return no

        borrower_is_warden = borrower.get("status") == "warden"
        first = _day(loan["first_day"])
        last = _day(loan["last_day"])

        if wish == "extend":
            if (borrower.get("debt") or 0) >= 40:                 # rule 8
                return no
            if loan.get("extended"):                              # rule 11
                return no
            if (last - today).days < 1:
                return no
            new_last = _day(fields.get("last_day"))
            if new_last is None:
                return undecided
            added = (new_last - last).days
            if added < 1 or added > (3 if kind == "hand" else 1):
                return no
            start = last + timedelta(days=1)
            if kind == "motor" and _has_sunday(start, new_last):  # rule 6
                return no
            if _conflict(item, start, new_last, loans, skip=loan["loan"]):
                return no
            return {"do": "extend", "args": {
                "loan": loan["loan"],
                "last_day": new_last.isoformat(),
            }}

        if wish == "cancel":                                      # rule 12
            ahead = (first - today).days
            if ahead < 1:
                return no
            if borrower_is_warden or ahead >= 3:
                charge = 0
            else:
                charge = math.ceil(_price(item["day_fee"], first, last) / 2)
            return {"do": "cancel", "args": {
                "loan": loan["loan"],
                "fee": int(charge),
            }}

        # returned, rule 13
        back = _day(fields.get("returned_on")) or today
        late = max((back - last).days, 0)
        if kind == "hand":
            late = max(late - 1, 0)
        if borrower_is_warden:
            charge = 0
        else:
            charge = min(math.floor(fee * 3 * late / 2), 30)
        if fields.get("dirty") is True:
            charge += 8
        return {"do": "close_loan", "args": {
            "loan": loan["loan"],
            "charge": int(charge),
        }}

    # ------------------------------------------------------------ leases
    if wish == "end_lease":
        plot = _find(plots, "plot", fields.get("plot"))
        if plot is None:
            return undecided
        if plot.get("member") != sender:                          # rule 14
            return no
        if writer is None:
            return undecided
        leave = _day(fields.get("leave_on"))

        if writer.get("status") == "trial":                       # rule 16
            earliest = today + timedelta(days=14)
            if leave is None:
                end = earliest
            elif leave < earliest:
                return no
            else:
                end = leave
        else:                                                     # rule 15
            if (writer.get("debt") or 0) > 0:
                return no
            bound = today + timedelta(days=170)
            if leave is not None and leave > bound:
                bound = leave
            candidates = [
                date(bound.year, 3, 31),
                date(bound.year, 10, 31),
                date(bound.year + 1, 3, 31),
            ]
            end = next(d for d in candidates if d >= bound)
        return {"do": "end_lease", "args": {
            "plot": plot["plot"],
            "end_date": end.isoformat(),
        }}

    # ------------------------------------------------- everything else
    return undecided

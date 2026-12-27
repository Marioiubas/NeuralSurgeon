import datetime


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    NOT_ALLOWED = {"do": "not_allowed"}
    NOT_DECIDED = {"do": "not_decided"}

    def day(text):
        if not text:
            return None
        return datetime.date.fromisoformat(str(text)[:10])

    def find(table, key, value):
        if value is None:
            return None
        for row in tables.get(table, []):
            if row.get(key) == value:
                return row
        return None

    def days_of(first, last):
        n = (last - first).days + 1
        return [first + datetime.timedelta(days=i) for i in range(max(n, 0))]

    def has_sunday(first, last):
        return any(d.weekday() == 6 for d in days_of(first, last))

    def price_of(item, first, last):
        count = sum(1 for d in days_of(first, last) if d.weekday() != 6)
        return int(item["day_fee"] * count)

    def debt_of(member):
        return member.get("debt") or 0

    def is_taken(item, first, last, own_loan=None):
        # Rule 7; motor machines need one empty day between two loans.
        pad = datetime.timedelta(days=1 if item["kind"] == "motor" else 0)
        for row in tables.get("LOANS", []):
            if row["item"] != item["item"]:
                continue
            if own_loan is not None and row["loan"] == own_loan:
                continue
            if first <= day(row["last_day"]) + pad and last >= day(row["first_day"]) - pad:
                return True
        return False

    today = day(received)
    clock = str(received)[11:13]
    hour = int(clock) if clock.isdigit() else 0
    writer = find("MEMBERS", "member", sender)
    wish = fields.get("wish")

    # ---------------------------------------------------------------- borrow
    if wish == "borrow":
        item = find("EQUIPMENT", "item", fields.get("item"))
        if item is None:
            return NOT_DECIDED
        if writer is None:
            return NOT_ALLOWED
        kind = item["kind"]
        warden = writer["status"] == "warden"

        if debt_of(writer) >= 40:                                   # rule 8
            return NOT_ALLOWED
        if writer["status"] == "trial" and kind != "hand":          # rule 5
            return NOT_ALLOWED
        if kind == "motor" and not writer.get("motor_course"):      # rule 5
            return NOT_ALLOWED

        first = day(fields.get("first_day"))
        last = day(fields.get("last_day"))
        if first is None or last is None:
            return NOT_DECIDED
        if last < first or first < today:
            return NOT_ALLOWED

        ahead = (first - today).days
        if ahead > 30:                                              # rule 4
            return NOT_ALLOWED

        if not warden:
            longest = {"hand": 5, "motor": 2, "trailer": 1}[kind]
            if (last - first).days + 1 > longest:                   # rule 2
                return NOT_ALLOWED
            if kind == "hand":                                      # rule 3
                needed = 0 if hour < 11 else 1
            else:
                needed = 3
            if ahead < needed:
                return NOT_ALLOWED
            if kind == "motor" and has_sunday(first, last):         # rule 6
                return NOT_ALLOWED

        if is_taken(item, first, last):                             # rule 7
            return NOT_ALLOWED

        return {"do": "lend", "args": {
            "item": item["item"],
            "first_day": first.isoformat(),
            "last_day": last.isoformat(),
            "price": price_of(item, first, last),
        }}

    # ------------------------------------------------ extend, cancel, returned
    if wish in ("extend", "cancel", "returned"):
        loan = find("LOANS", "loan", fields.get("loan"))
        if loan is None:
            return NOT_DECIDED
        item = find("EQUIPMENT", "item", loan["item"])
        if item is None:
            return NOT_DECIDED

        # Rule 14: the borrower, or a warden for anyone.
        writer_is_warden = writer is not None and writer["status"] == "warden"
        if loan["member"] != sender and not writer_is_warden:
            return NOT_ALLOWED

        borrower = find("MEMBERS", "member", loan["member"]) or {}
        borrower_is_warden = borrower.get("status") == "warden"
        kind = item["kind"]
        first = day(loan["first_day"])
        old_last = day(loan["last_day"])

        if wish == "extend":
            if loan.get("extended"):
                return NOT_ALLOWED
            if debt_of(borrower) >= 40:
                return NOT_ALLOWED
            if (old_last - today).days < 1:
                return NOT_ALLOWED
            new_last = day(fields.get("last_day"))
            if new_last is None:
                return NOT_DECIDED
            added = (new_last - old_last).days
            if added < 1 or added > (3 if kind == "hand" else 1):
                return NOT_ALLOWED
            added_first = old_last + datetime.timedelta(days=1)
            if kind == "motor" and has_sunday(added_first, new_last):
                return NOT_ALLOWED
            if is_taken(item, added_first, new_last, loan["loan"]):
                return NOT_ALLOWED
            return {"do": "extend", "args": {
                "loan": loan["loan"],
                "last_day": new_last.isoformat(),
            }}

        if wish == "cancel":
            ahead = (first - today).days
            if ahead < 1:
                return NOT_ALLOWED
            if ahead >= 3 or borrower_is_warden:
                fee = 0
            else:
                fee = (price_of(item, first, old_last) + 1) // 2
            return {"do": "cancel", "args": {"loan": loan["loan"], "fee": int(fee)}}

        # returned
        returned_on = day(fields.get("returned_on")) or today
        late = max((returned_on - old_last).days, 0)
        if kind == "hand":
            late = max(late - 1, 0)
        if borrower_is_warden:
            charge = 0
        else:
            charge = min(int(late * item["day_fee"] * 3 // 2), 30)
        if fields.get("dirty") is True:
            charge += 8
        return {"do": "close_loan", "args": {"loan": loan["loan"], "charge": int(charge)}}

    # ------------------------------------------------------------- end_lease
    if wish == "end_lease":
        plot = find("PLOTS", "plot", fields.get("plot"))
        if plot is None:
            return NOT_DECIDED
        if writer is None or plot.get("member") != sender:          # rule 14
            return NOT_ALLOWED
        leave_on = day(fields.get("leave_on"))

        if writer["status"] == "trial":                             # rule 16
            earliest = today + datetime.timedelta(days=14)
            if leave_on is None:
                end = earliest
            elif leave_on < earliest:
                return NOT_ALLOWED
            else:
                end = leave_on
        else:                                                       # rule 15
            if debt_of(writer) > 0:
                return NOT_ALLOWED
            earliest = today + datetime.timedelta(days=170)
            if leave_on is not None and leave_on > earliest:
                earliest = leave_on
            candidates = [
                datetime.date(earliest.year, 3, 31),
                datetime.date(earliest.year, 10, 31),
                datetime.date(earliest.year + 1, 3, 31),
            ]
            end = next(d for d in candidates if d >= earliest)

        return {"do": "end_lease", "args": {
            "plot": plot["plot"],
            "end_date": end.isoformat(),
        }}

    # ----------------------------------------------------- everything else
    return NOT_DECIDED

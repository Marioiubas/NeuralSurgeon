import datetime
from fractions import Fraction


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    NOT_ALLOWED = {"do": "not_allowed"}
    NOT_DECIDED = {"do": "not_decided"}
    ONE_DAY = datetime.timedelta(days=1)

    def to_date(value):
        if value is None:
            return None
        if isinstance(value, datetime.datetime):
            return value.date()
        if isinstance(value, datetime.date):
            return value
        return datetime.date.fromisoformat(str(value)[:10])

    def find(table, key):
        if key is None:
            return None
        for row in tables.get(table, []):
            if row["id"] == key:
                return row
        return None

    def is_open(day):
        return 1 <= day.weekday() <= 5  # Tuesday to Saturday

    def command(name, **args):
        return {"do": name, "args": args}

    now = datetime.datetime.fromisoformat(received)
    today = now.date()
    bookings = tables.get("BOOKINGS", [])

    wish = fields.get("wish")
    if wish not in ("borrow", "extend", "repair", "store", "cancel"):
        return NOT_DECIDED

    person = find("PEOPLE", sender)
    if person is None:
        return NOT_DECIDED
    group = person["group"]
    club = group == "club"
    trade = group == "trade"

    day = to_date(fields.get("day"))
    length = fields.get("length")

    def debt_blocks():
        if (person.get("owes_cents") or 0) <= 2000:
            return False
        return trade or fields.get("pays_debt") is not True

    def loan_conflict(bike_id, first, last, skip_id=None):
        # At least one whole free day between two loans of the same bike.
        for b in bookings:
            if b.get("service") is not None or b["bike"] != bike_id:
                continue
            if skip_id is not None and b["id"] == skip_id:
                continue
            b_first = to_date(b["first_day"])
            b_last = to_date(b["last_day"])
            if b_first <= last + ONE_DAY and b_last >= first - ONE_DAY:
                return True
        return False

    # ---------------------------------------------------------- borrow
    if wish == "borrow":
        bike = find("BIKES", fields.get("bike"))
        if bike is None or day is None:
            return NOT_DECIDED
        if bike.get("owner") is not None:
            return NOT_ALLOWED
        days = 3 if length is None else length
        cargo = bike["kind"] == "cargo"
        limit = 10 if club else 2 if trade else 4
        if days < 1 or days > limit:
            return NOT_ALLOWED
        if trade and not cargo:
            return NOT_ALLOWED
        if not is_open(day):
            return NOT_ALLOWED
        if (day - today).days < (3 if cargo else 1):
            return NOT_ALLOWED
        age = fields.get("rider_age")
        if bike["kind"] == "electric" and age is not None and age < 16:
            return NOT_ALLOWED
        if debt_blocks():
            return NOT_ALLOWED
        last = day + datetime.timedelta(days=days - 1)
        if loan_conflict(bike["id"], day, last):
            return NOT_ALLOWED
        return command("lend", bike=bike["id"], first_day=day.isoformat(),
                       days=days)

    # ---------------------------------------------------------- extend
    if wish == "extend":
        booking = find("BOOKINGS", fields.get("booking"))
        if booking is None or booking.get("service") is not None:
            return NOT_DECIDED
        if booking["person"] != sender:
            return NOT_ALLOWED
        old_last = to_date(booking["last_day"])
        if day is not None:
            extra = (day - old_last).days
        elif length is not None:
            extra = length
        else:
            extra = 1
        if extra < 1 or extra > 3:
            return NOT_ALLOWED
        deadline = datetime.datetime.combine(old_last - ONE_DAY,
                                             datetime.time(18, 0))
        if now.replace(tzinfo=None) > deadline:
            return NOT_ALLOWED
        new_last = old_last + datetime.timedelta(days=extra)
        # Only the added days can cause a new conflict.
        if loan_conflict(booking["bike"], old_last + ONE_DAY, new_last,
                         booking["id"]):
            return NOT_ALLOWED
        return command("extend", booking=booking["id"],
                       last_day=new_last.isoformat())

    # ---------------------------------------------------------- repair
    if wish == "repair":
        bike = find("BIKES", fields.get("bike"))
        service = find("SERVICES", fields.get("service"))
        if bike is None or service is None:
            return NOT_DECIDED
        if bike.get("owner") is None:
            return NOT_ALLOWED
        if bike["owner"] != sender and not trade:
            return NOT_ALLOWED
        electric = bike["kind"] == "electric"
        brake = service.get("name") == "brake service"

        def repair_day_ok(d):
            if not is_open(d):
                return False
            if electric and d.weekday() not in (1, 3):
                return False
            ahead = (d - today).days
            if brake:
                if ahead == 0:
                    return now.hour < 10
                return ahead > 0
            if ahead < (1 if club else 2):
                return False
            count = 0
            for b in bookings:
                if b.get("service") is None:
                    continue
                if to_date(b["first_day"]) <= d <= to_date(b["last_day"]):
                    count += 1
            return count < 2

        if day is None:
            for offset in range(0, 3700):
                candidate = today + datetime.timedelta(days=offset)
                if repair_day_ok(candidate):
                    day = candidate
                    break
            else:
                return NOT_ALLOWED
        elif not repair_day_ok(day):
            return NOT_ALLOWED
        return command("repair", bike=bike["id"], service=service["id"],
                       day=day.isoformat())

    # ---------------------------------------------------------- store
    if wish == "store":
        bike = find("BIKES", fields.get("bike"))
        if bike is None:
            return NOT_DECIDED
        if bike.get("owner") is None or bike["owner"] != sender:
            return NOT_ALLOWED
        if bike["kind"] == "cargo":
            return NOT_ALLOWED
        first = today if day is None else day
        if first < today or not is_open(first):
            return NOT_ALLOWED
        weeks = 4 if length is None else length
        if bike["kind"] == "electric":
            limit = 4
        else:
            limit = 12 if club else 8
        if weeks < 1 or weeks > limit:
            return NOT_ALLOWED
        if debt_blocks():
            return NOT_ALLOWED
        return command("store", bike=bike["id"], first_day=first.isoformat(),
                       weeks=weeks)

    # ---------------------------------------------------------- cancel
    booking = find("BOOKINGS", fields.get("booking"))
    if booking is None:
        return NOT_DECIDED
    if booking["person"] != sender:
        return NOT_ALLOWED
    ahead = (to_date(booking["first_day"]) - today).days
    if ahead < 1:
        return NOT_ALLOWED
    if ahead >= 3:
        fee = 0
    elif booking.get("service") is None:
        fee = 0 if club else 4
    else:
        service = find("SERVICES", booking["service"])
        if service is None:
            return NOT_DECIDED
        percent = 10 if club else 15
        amount = Fraction(str(service["price_euros"])) * percent / 100
        fee = int(-((-amount) // 1))  # round up to whole euros
    return command("cancel", booking=booking["id"], fee=fee)

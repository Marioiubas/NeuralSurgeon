import datetime
from fractions import Fraction

OPEN_WEEKDAYS = {1, 2, 3, 4, 5}      # Tuesday to Saturday (Monday = 0)
ELECTRIC_REPAIR_WEEKDAYS = {1, 3}    # Tuesday and Thursday


def _to_date(value):
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    return datetime.date.fromisoformat(str(value)[:10])


def _find(rows, row_id):
    if row_id is None:
        return None
    for row in rows:
        if row["id"] == row_id:
            return row
    return None


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    not_allowed = {"do": "not_allowed"}
    not_decided = {"do": "not_decided"}

    def command(name, **args):
        return {"do": name, "args": args}

    def plus(day, n):
        return day + datetime.timedelta(days=n)

    now = datetime.datetime.fromisoformat(str(received)[:19])
    today = now.date()

    people = tables.get("PEOPLE", [])
    bikes = tables.get("BIKES", [])
    services = tables.get("SERVICES", [])
    bookings = tables.get("BOOKINGS", [])

    person = _find(people, sender) or {}
    group = person.get("group", "public")
    owes = person.get("owes_cents") or 0
    club = group == "club"
    trade = group == "trade"

    wish = fields.get("wish")
    day = _to_date(fields.get("day"))
    length = fields.get("length")

    # Rule 6
    debt_blocks = owes > 2000 and (trade or fields.get("pays_debt") is not True)

    # ---------------------------------------------------------- borrow
    if wish == "borrow":
        bike = _find(bikes, fields.get("bike"))
        if bike is None or day is None:
            return not_decided
        days = 3 if length is None else int(length)

        if bike["owner"] is not None:
            return not_allowed
        cargo = bike["kind"] == "cargo"
        if day.weekday() not in OPEN_WEEKDAYS:
            return not_allowed
        if day < plus(today, 3 if cargo else 1):
            return not_allowed

        limit = 10 if club else 2 if trade else 4
        if days < 1 or days > limit:
            return not_allowed
        if trade and not cargo:
            return not_allowed

        age = fields.get("rider_age")
        if bike["kind"] == "electric" and age is not None and age < 16:
            return not_allowed

        if debt_blocks:
            return not_allowed

        last = plus(day, days - 1)
        for b in bookings:
            if b["service"] is not None or b["bike"] != bike["id"]:
                continue
            # at least one whole free day between two loans
            if (day <= plus(_to_date(b["last_day"]), 1)
                    and plus(last, 1) >= _to_date(b["first_day"])):
                return not_allowed
        return command("lend", bike=bike["id"],
                       first_day=day.isoformat(), days=days)

    # ---------------------------------------------------------- extend
    if wish == "extend":
        booking = _find(bookings, fields.get("booking"))
        if booking is None or booking["service"] is not None:
            return not_decided
        if booking["person"] != sender:
            return not_allowed

        first = _to_date(booking["first_day"])
        old_last = _to_date(booking["last_day"])
        if day is not None:
            extra = (day - old_last).days
        elif length is not None:
            extra = int(length)
        else:
            extra = 1
        if extra < 1 or extra > 3:
            return not_allowed

        deadline = datetime.datetime.combine(plus(old_last, -1),
                                             datetime.time(18, 0))
        if now > deadline:
            return not_allowed

        new_last = plus(old_last, extra)
        for b in bookings:
            if (b["id"] == booking["id"] or b["service"] is not None
                    or b["bike"] != booking["bike"]):
                continue
            if (_to_date(b["last_day"]) >= first
                    and _to_date(b["first_day"]) <= plus(new_last, 1)):
                return not_allowed
        return command("extend", booking=booking["id"],
                       last_day=new_last.isoformat())

    # ---------------------------------------------------------- repair
    if wish == "repair":
        bike = _find(bikes, fields.get("bike"))
        service = _find(services, fields.get("service"))
        if bike is None or service is None:
            return not_decided
        if bike["owner"] is None:
            return not_allowed
        if bike["owner"] != sender and not trade:
            return not_allowed

        brake = str(service["name"]).strip().lower() == "brake service"
        electric = bike["kind"] == "electric"

        repairs = [(_to_date(b["first_day"]), _to_date(b["last_day"]))
                   for b in bookings if b["service"] is not None]

        def day_ok(d):
            if d.weekday() not in OPEN_WEEKDAYS:
                return False
            if electric and d.weekday() not in ELECTRIC_REPAIR_WEEKDAYS:
                return False
            if brake:
                if d > today:
                    return True
                return d == today and now.time() < datetime.time(10, 0)
            if d < plus(today, 1 if club else 2):
                return False
            return sum(1 for a, z in repairs if a <= d <= z) < 2

        if day is None:
            for n in range(5000):
                candidate = plus(today, n)
                if day_ok(candidate):
                    day = candidate
                    break
            else:
                return not_allowed
        elif not day_ok(day):
            return not_allowed
        return command("repair", bike=bike["id"], service=service["id"],
                       day=day.isoformat())

    # ---------------------------------------------------------- store
    if wish == "store":
        bike = _find(bikes, fields.get("bike"))
        if bike is None:
            return not_decided
        if bike["owner"] is None or bike["owner"] != sender:
            return not_allowed
        if bike["kind"] == "cargo":
            return not_allowed

        first = today if day is None else day
        if first < today or first.weekday() not in OPEN_WEEKDAYS:
            return not_allowed

        weeks = 4 if length is None else int(length)
        if bike["kind"] == "electric":
            limit = 4
        else:
            limit = 12 if club else 8
        if weeks < 1 or weeks > limit:
            return not_allowed

        if debt_blocks:
            return not_allowed
        return command("store", bike=bike["id"],
                       first_day=first.isoformat(), weeks=weeks)

    # ---------------------------------------------------------- cancel
    if wish == "cancel":
        booking = _find(bookings, fields.get("booking"))
        if booking is None:
            return not_decided
        if booking["person"] != sender:
            return not_allowed

        ahead = (_to_date(booking["first_day"]) - today).days
        if ahead < 1:
            return not_allowed
        if ahead >= 3:
            fee = 0
        elif booking["service"] is None:
            fee = 0 if club else 4
        else:
            service = _find(services, booking["service"])
            if service is None:
                return not_decided
            percent = 10 if club else 15
            cost = Fraction(str(service["price_euros"])) * percent / 100
            fee = -((-cost.numerator) // cost.denominator)  # round up
        return command("cancel", booking=booking["id"], fee=int(fee))

    return not_decided

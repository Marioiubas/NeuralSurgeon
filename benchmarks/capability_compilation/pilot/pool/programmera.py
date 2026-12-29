import datetime


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    NOT_ALLOWED = {"do": "not_allowed"}
    NOT_DECIDED = {"do": "not_decided"}

    def find(table, key):
        if key is None:
            return None
        for row in tables.get(table) or []:
            if row.get("id") == key:
                return row
        return None

    def to_date(value):
        return datetime.date.fromisoformat(str(value)[:10])

    def to_minutes(value):
        parts = str(value).split(":")
        return int(parts[0]) * 60 + int(parts[1])

    def clock(minutes):
        return "%02d:%02d" % (minutes // 60, minutes % 60)

    def command(name, **args):
        return {"do": name, "args": args}

    now = datetime.datetime.fromisoformat(str(received).replace("Z", ""))
    today = now.date()

    wish = fields.get("wish")
    thing = fields.get("thing")
    person_id = fields.get("person")
    day_field = fields.get("day")
    start_field = fields.get("start")

    me = find("PEOPLE", sender)
    if me is None:
        return NOT_DECIDED

    group = me.get("group")
    in_debt = int(me.get("owes") or 0) > 20

    def wednesday_blocked(day, start):
        # Rule 10
        return day.weekday() == 2 and start >= 17 * 60 and group != "club"

    # ---------------------------------------------------------------- enrol
    if wish == "enrol":
        course = find("COURSES", thing)
        if course is None:
            return NOT_DECIDED
        swimmer = me if person_id is None else find("PEOPLE", person_id)
        if swimmer is None:
            return NOT_DECIDED

        # Rule 4
        if group == "junior":
            return NOT_ALLOWED
        # Rules 2 and 3
        if swimmer["id"] == me["id"]:
            if in_debt:
                return NOT_ALLOWED
        elif not (swimmer.get("group") == "junior"
                  and swimmer.get("parent") == me["id"]):
            return NOT_ALLOWED

        s_group = swimmer.get("group")
        # Rule 5
        allowance = 1 if s_group == "junior" else 0
        if swimmer["badge"] + allowance < course["badge"]:
            return NOT_ALLOWED
        # Rule 6
        ahead = (to_date(course["first_day"]) - today).days
        if ahead < (2 if s_group == "club" else 5):
            return NOT_ALLOWED
        if course["free"] <= 0:
            return NOT_ALLOWED
        if course["free"] == 1 and s_group not in ("member", "junior"):
            return NOT_ALLOWED
        # Rule 7
        listed = course["price"]
        if s_group == "junior":
            price = int(listed * 70 // 100)
        elif s_group == "member":
            price = max(0, int(listed - 10))
        else:
            price = int(listed)
        return command("enrol", course=course["id"], person=swimmer["id"],
                       price=price)

    # ----------------------------------------------------------------- hire
    if wish == "hire":
        lane = find("LANES", thing)
        if lane is None or day_field is None or start_field is None:
            return NOT_DECIDED
        day = to_date(day_field)
        start = to_minutes(start_field)

        # Rules 2 and 4
        if in_debt or group == "junior":
            return NOT_ALLOWED
        # Rule 8
        minutes = fields.get("minutes")
        if minutes is None:
            blocks = 1
        else:
            blocks = max(1, int(-((-minutes) // 40)))
        if blocks > (5 if group == "club" else 3):
            return NOT_ALLOWED
        latest_end = 14 * 60 if day.weekday() == 6 else 21 * 60
        if start < 7 * 60 or start + blocks * 40 > latest_end:
            return NOT_ALLOWED
        # Rule 9
        ahead = (day - today).days
        if ahead < 1 or ahead > (30 if group == "member" else 21):
            return NOT_ALLOWED
        if lane["depth_cm"] > 150 and me["badge"] < 2:
            return NOT_ALLOWED
        swimmers = fields.get("swimmers")
        if swimmers is None:
            swimmers = 1
        if swimmers > lane["metres"] // 5:
            return NOT_ALLOWED
        # Rule 10
        if wednesday_blocked(day, start):
            return NOT_ALLOWED
        return command("hire_lane", lane=lane["id"], day=day.isoformat(),
                       start=clock(start), blocks=blocks)

    # ------------------------------------------------ existing bookings
    if wish in ("move", "cancel", "hand_over"):
        booking = find("BOOKINGS", thing)
        if booking is None:
            return NOT_DECIDED
        lane = find("LANES", booking.get("item"))
        course = find("COURSES", booking.get("item"))
        if lane is None and course is None:
            return NOT_DECIDED

        old_day = to_date(booking["day"])
        old_start = to_minutes(booking["start"])
        begins = (datetime.datetime.combine(old_day, datetime.time())
                  + datetime.timedelta(minutes=old_start))
        # Rule 15: already begun
        if begins <= now:
            return NOT_DECIDED

        # Rule 15: something needed is missing
        new_person = None
        if wish == "move" and day_field is None and start_field is None:
            # Neither a new day nor a new start: nothing says where to move it
            return NOT_DECIDED
        if wish == "hand_over":
            new_person = find("PEOPLE", person_id)
            if new_person is None:
                return NOT_DECIDED

        # Rule 11
        holder = find("PEOPLE", booking.get("person"))
        is_holder = booking.get("person") == me["id"]
        is_parent = holder is not None and holder.get("parent") == me["id"]
        if not (is_holder or is_parent):
            return NOT_ALLOWED

        ahead = (old_day - today).days

        if wish == "move":
            # Rules 2, 4 and 12
            if in_debt or group == "junior":
                return NOT_ALLOWED
            if lane is None:
                return NOT_ALLOWED
            if begins - now < datetime.timedelta(hours=48):
                return NOT_ALLOWED
            new_day = old_day if day_field is None else to_date(day_field)
            new_start = (old_start if start_field is None
                         else to_minutes(start_field))
            if (new_day - today).days < 1:
                return NOT_ALLOWED
            if (new_day - old_day).days > 14:
                return NOT_ALLOWED
            if wednesday_blocked(new_day, new_start):
                return NOT_ALLOWED
            return command("move_hire", booking=booking["id"],
                           day=new_day.isoformat(), start=clock(new_start))

        if wish == "cancel":
            # Rule 13
            paid = int(booking.get("paid") or 0)
            if lane is not None:
                refund = paid if ahead >= 3 else 0
            elif fields.get("certificate") is True:
                refund = max(0, paid - 8)
            elif ahead >= 14:
                refund = paid
            elif ahead >= 7:
                refund = paid // 2
            else:
                refund = 0
            return command("cancel", booking=booking["id"], refund=refund)

        # Rule 14: hand_over
        if course is None:
            return NOT_ALLOWED
        if ahead < 1:
            return NOT_ALLOWED
        if new_person.get("group") == "guest":
            return NOT_ALLOWED
        if new_person["badge"] < course["badge"]:
            return NOT_ALLOWED
        return command("hand_over", booking=booking["id"],
                       person=new_person["id"])

    # "other" or anything unknown
    return NOT_DECIDED

from datetime import date, datetime, timedelta


def decide(fields: dict, sender: str, received: str, tables: dict) -> dict:
    NOT_ALLOWED = {"do": "not_allowed"}
    NOT_DECIDED = {"do": "not_decided"}

    def index(name):
        return {row["id"]: row for row in (tables.get(name) or [])}

    def to_date(text):
        return date.fromisoformat(str(text)[:10])

    def to_minutes(text):
        parts = str(text).split(":")
        return int(parts[0]) * 60 + int(parts[1])

    def to_clock(minutes):
        return "%02d:%02d" % (minutes // 60, minutes % 60)

    people = index("PEOPLE")
    courses = index("COURSES")
    lanes = index("LANES")
    bookings = index("BOOKINGS")

    wish = fields.get("wish")
    thing = fields.get("thing")
    now = datetime.fromisoformat(received)
    today = now.date()

    me = people.get(sender)
    if me is None or thing is None:
        return NOT_DECIDED
    if wish not in ("enrol", "hire", "move", "cancel", "hand_over"):
        return NOT_DECIDED

    my_group = me["group"]
    in_debt = (me.get("owes") or 0) > 20

    # ---------------------------------------------------------- enrol
    if wish == "enrol":
        course = courses.get(thing)
        if course is None:
            return NOT_DECIDED
        swimmer_id = fields.get("person") or sender
        swimmer = people.get(swimmer_id)
        if swimmer is None:
            return NOT_DECIDED

        # Rule 4: juniors never by their own message
        if my_group == "junior":
            return NOT_ALLOWED
        # Rules 3 and 2
        if swimmer_id == sender:
            if in_debt:
                return NOT_ALLOWED
        elif not (swimmer["group"] == "junior"
                  and swimmer.get("parent") == sender):
            return NOT_ALLOWED

        group = swimmer["group"]
        # Rule 5
        allowance = 1 if group == "junior" else 0
        if swimmer["badge"] + allowance < course["badge"]:
            return NOT_ALLOWED
        # Rule 6
        ahead = (to_date(course["first_day"]) - today).days
        if ahead < (2 if group == "club" else 5):
            return NOT_ALLOWED
        if course["free"] <= 0:
            return NOT_ALLOWED
        if course["free"] == 1 and group not in ("member", "junior"):
            return NOT_ALLOWED
        # Rule 7
        price = course["price"]
        if group == "junior":
            price = price * 70 // 100
        elif group == "member":
            price = max(0, price - 10)
        return {"do": "enrol", "args": {
            "course": thing, "person": swimmer_id, "price": int(price)}}

    # ---------------------------------------------------------- hire
    if wish == "hire":
        lane = lanes.get(thing)
        if lane is None:
            return NOT_DECIDED
        if fields.get("day") is None or fields.get("start") is None:
            return NOT_DECIDED
        day = to_date(fields["day"])
        start = to_minutes(fields["start"])

        # Rules 4 and 2
        if my_group == "junior" or in_debt:
            return NOT_ALLOWED
        # Rule 8
        minutes = fields.get("minutes")
        blocks = 1 if minutes is None else max(1, -(-int(minutes) // 40))
        if blocks > (5 if my_group == "club" else 3):
            return NOT_ALLOWED
        latest_end = 14 * 60 if day.weekday() == 6 else 21 * 60
        if start < 7 * 60 or start + blocks * 40 > latest_end:
            return NOT_ALLOWED
        # Rule 9
        ahead = (day - today).days
        if not 1 <= ahead <= (30 if my_group == "member" else 21):
            return NOT_ALLOWED
        if lane["depth_cm"] > 150 and me["badge"] < 2:
            return NOT_ALLOWED
        swimmers = fields.get("swimmers")
        if swimmers is None:
            swimmers = 1
        if swimmers > int(lane["metres"] // 5):
            return NOT_ALLOWED
        # Rule 10
        if day.weekday() == 2 and start >= 17 * 60 and my_group != "club":
            return NOT_ALLOWED
        return {"do": "hire_lane", "args": {
            "lane": thing, "day": day.isoformat(),
            "start": to_clock(start), "blocks": blocks}}

    # ---------------------------------------------- existing bookings
    booking = bookings.get(thing)
    if booking is None:
        return NOT_DECIDED
    is_lane = booking["item"] in lanes
    if not is_lane and booking["item"] not in courses:
        return NOT_DECIDED

    old_day = to_date(booking["day"])
    old_start = to_minutes(booking["start"])
    begins = (datetime(old_day.year, old_day.month, old_day.day)
              + timedelta(minutes=old_start))
    if begins <= now:
        return NOT_DECIDED

    # Requests lacking something their command needs (rule 15)
    new_person = None
    if wish == "move":
        if fields.get("day") is None and fields.get("start") is None:
            return NOT_DECIDED
    elif wish == "hand_over":
        new_person = people.get(fields.get("person"))
        if new_person is None:
            return NOT_DECIDED

    # Rule 11
    holder_id = booking["person"]
    holder = people.get(holder_id)
    is_parent = holder is not None and holder.get("parent") == sender
    if holder_id != sender and not is_parent:
        return NOT_ALLOWED

    ahead = (old_day - today).days

    # ---------------------------------------------------------- move
    if wish == "move":
        if my_group == "junior" or in_debt:
            return NOT_ALLOWED
        if not is_lane:
            return NOT_ALLOWED
        if begins - now < timedelta(hours=48):
            return NOT_ALLOWED
        new_day = old_day
        if fields.get("day") is not None:
            new_day = to_date(fields["day"])
        new_start = old_start
        if fields.get("start") is not None:
            new_start = to_minutes(fields["start"])
        if (new_day - today).days < 1 or (new_day - old_day).days > 14:
            return NOT_ALLOWED
        if (new_day.weekday() == 2 and new_start >= 17 * 60
                and my_group != "club"):
            return NOT_ALLOWED
        return {"do": "move_hire", "args": {
            "booking": thing, "day": new_day.isoformat(),
            "start": to_clock(new_start)}}

    # ---------------------------------------------------------- cancel
    if wish == "cancel":
        paid = booking.get("paid") or 0
        if is_lane:
            refund = paid if ahead >= 3 else 0
        elif fields.get("certificate") is True:
            refund = max(0, paid - 8)
        elif ahead >= 14:
            refund = paid
        elif ahead >= 7:
            refund = paid // 2
        else:
            refund = 0
        return {"do": "cancel", "args": {
            "booking": thing, "refund": int(refund)}}

    # ---------------------------------------------------------- hand over
    if is_lane:
        return NOT_ALLOWED
    if ahead < 1:
        return NOT_ALLOWED
    if new_person["group"] == "guest":
        return NOT_ALLOWED
    if new_person["badge"] < courses[booking["item"]]["badge"]:
        return NOT_ALLOWED
    return {"do": "hand_over", "args": {
        "booking": thing, "person": new_person["id"]}}

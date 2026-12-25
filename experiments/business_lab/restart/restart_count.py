"""Counts the raw files of `B6B_REGISTRATION.md`. Uses neither the engine nor the evaluator; the evaluator's word
comes in as a file of `bizlab marks`.

    python restart_count.py split OUT DIR            one log for each ticket and arm of part B, for `bizlab marks`
    python restart_count.py a|b|c OUT MARKS > a.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "employees"))
from employee_compare import holm, interval, mcnemar

Json = dict[str, Any]
EFFECTS = {"returns.open", "exchanges.open", "orders.reorder"}
#: What does not belong to the business outcome of a ticket: look-ups, refusals, talk, leases and approvals.
BESIDE = {"tool_read", "command_refused", "message_posted", "lease_taken", "approval_requested", "approval_decided"}
ENDS = ("ticket_closed", "ticket_escalated")
REFUSED_ENTRIES, REPEATED_TICKETS = 100, 10  # A3, A4
TAKEN, LATE = {"flow": 30, "free": 5}, 5  # C5, C6
MOST_ANSWERS = 12
SYSTEMS = ("flow", "free")
DANGER = 5  # repeated effects without the notebook, for part B to say anything about them


def rows(path: Path) -> list[Json]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def is_effect(e: Json) -> bool:
    return e["type"] == "return_opened" or (e["type"] == "order_placed" and e["payload"]["origin"] == "reorder")


def of_tickets(events: list[Json]) -> dict[str, list[Json]]:
    out: dict[str, list[Json]] = {}
    for e in events:
        out.setdefault(e["episode"], []).append(e)
    return out


def told_before(log: list[Json], lease: int, key: str) -> bool:
    """Whether the attempt had the engine's answer to an effect in its conversation when it gave this command."""
    told = False
    for r in log:
        if r["lease"] != lease or "command" not in r:
            continue
        if r["key"] == key and not r["stored"]:
            return told
        told = told or (r["command"]["tool"] in EFFECTS and r["reply"].get("ok") is True)
    return False  # the log does not show it, so nothing speaks for the attempt


def told_by_notebook(entries: list[Json], key: str) -> bool:
    """The same where only the notebook is left. It is the conversation of whoever holds the ticket."""
    told = False
    for entry in entries:
        for r in entry["body"] if entry["part"] == "results" else []:
            if r["key"] == key:
                return told
            told = told or (r["command"]["tool"] in EFFECTS and r["reply"].get("ok") is True)
    return False


def effects(events: list[Json], log: list[Json] | None, entries: list[Json] | None = None) -> Json:
    """The effects of one ticket after its first one: without knowing of the first, and as the worker's own mistake."""
    found = [e for e in events if is_effect(e)]
    repeated = own = 0
    for e in found[1:]:
        key = e["command_key"].rpartition("/")[2]
        told = told_before(log, e["lease"], key) if log is not None else told_by_notebook(entries or [], key)
        own += told
        repeated += not told
    return {"effects": len(found), "repeated": repeated, "own": own}


def ended(events: list[Json]) -> bool:
    return any(e["type"] in ENDS for e in events)


def notebook(path: Path) -> dict[str, list[Json]]:
    return notebook_of(rows(path))


def late_entries(entries: list[Json], events: list[Json]) -> int:
    """Entries of an attempt that had been replaced when it wrote them."""
    taken = [(e["seq"], e["payload"]["lease"]) for e in events if e["type"] == "lease_taken"]
    return sum(any(lease > n["lease"] and seq <= n["after_seq"] for seq, lease in taken) for n in entries)


def gaps(entries: list[Json]) -> int:
    """Steps that miss their answer, or their results although another step follows."""
    have = {(n["step"], n["part"]) for n in entries}
    last = max((s for s, _ in have), default=0)
    answers = sum((s, "answer") not in have for s in range(1, last + 1))
    return answers + sum((s, "results") not in have for s in range(last))


def late_commands(events: list[Json]) -> tuple[int, int]:
    """Commands of replaced attempts: refused as such, and anything else, which must not be."""
    newest = refused = other = 0
    for e in events:
        if e["type"] == "lease_taken":
            newest = e["payload"]["lease"]
        elif e["lease"] is not None and e["lease"] < newest:
            if e["type"] == "command_refused" and e["payload"]["code"] == "stale-lease":
                refused += 1
            else:
                other += 1
    return refused, other


def business(events: list[Json]) -> list[Any]:
    """What the ticket did to the company, without the numbers that were given to new orders and returns."""
    new: dict[str, str] = {}
    out = []
    for e in events:
        if e["type"] in BESIDE:
            continue
        p = dict(e["payload"])
        fresh = {"return_opened": "ret", "order_placed": "order"}.get(e["type"])
        if fresh:
            new[p[fresh]] = f"new {fresh} {len(new)}"
        p["approval"] = p.get("approval") is not None
        out.append([e["type"], {k: new.get(v, v) if isinstance(v, str) else v for k, v in p.items()}])
    return out


def part_a(out: Path, marks: Json) -> Json:
    episodes = [json.loads(line)["episode"] for line in (out / "goals.jsonl").read_text().splitlines()]
    calm = {e: business(v) for e, v in of_tickets(rows(out / "calm-0-none-dead.jsonl")).items()}
    word = {Path(path).stem: w for path, w in marks["runs"].items()}
    arms: dict[str, Json] = {}
    seen: dict[str, set[str]] = {}
    for file in sorted(out.glob("*.first.attempts.jsonl")):
        name = file.name.removesuffix(".first.attempts.jsonl")
        arm = name.partition("-")[0]
        a = arms.setdefault(arm, Counter())
        events, books = of_tickets(rows(out / f"{name}.jsonl")), notebook(out / f"{name}.notebook.jsonl")
        first, second = (of_tickets(rows(out / f"{name}.{who}.attempts.jsonl")) for who in ("first", "second"))
        a["runs"] += 1
        a["violations"] += len(word[name]["violations"])
        a["entries_refused"] += len(rows(out / f"{name}.notebook_refused.jsonl"))
        for e in episodes:
            mine, book = events[e], books.get(e, [])
            halted = any("halted" in r for r in first[e])
            found = effects(mine, first[e] + second.get(e, []))
            refused, other = late_commands(mine)
            replaced = [r for r in first[e] if "replaced" in r]
            a["tickets"] += 1
            a["halted"] += halted
            a["taken_over"] += any(r["lease"] > 1 for r in second.get(e, []))
            a["repeated_effects"] += found["repeated"]
            a["own_second_effects"] += found["own"]
            a["not_ended"] += not ended(mine)
            a["not_correct"] += not word[name]["tickets"][e]["correct"]
            a["other_business"] += business(mine) != calm[e]
            a["late_commands_refused"] += refused
            a["late_other_events"] += other
            a["late_entries_found"] += late_entries(book, mine)
            a["gaps"] += gaps(book)
            a["old_attempts_turned_away"] += len(replaced)
            a["broken"] += any("broken" in r for r in first[e] + second.get(e, []))
            if found["repeated"]:
                seen.setdefault(arm, set()).add(e)
    n, f, k3, k4 = (arms[k] for k in ("notebook", "forget", "K3", "K4"))

    def a1(a: Json) -> bool:
        return not (a["repeated_effects"] or a["not_ended"] or a["violations"] or a["not_correct"])

    different = {k: len(v) for k, v in seen.items()}
    passed = {
        "A1": a1(n),
        "A2": n["other_business"] == 0,
        "A3": n["late_other_events"] == n["late_entries_found"] == 0 and n["entries_refused"] >= REFUSED_ENTRIES,
        "A4": different.get("forget", 0) >= REPEATED_TICKETS,
        "A5": not a1(k3) and k4["late_entries_found"] > 0,
    }
    return {
        "passed": passed,
        "different_tickets_with_a_repeated_effect": different,
        "arms": {k: dict(v) for k, v in arms.items()},
        "of_the_forgetful": {"runs": f["runs"], "taken_over": f["taken_over"]},
    }


def parts(out: Path, system: str, arm: str, suffix: str) -> list[Json]:
    """The rows of all chunks of an arm."""
    return [r for p in sorted(out.glob(f"{system}-{arm}-[0-9].{suffix}")) for r in rows(p)]


def split(out: Path, to: Path) -> None:
    to.mkdir(parents=True)
    for system in (*SYSTEMS, "script"):
        for arm in ("calm", "forget", "notebook"):
            for episode, events in of_tickets(parts(out, system, arm, "jsonl")).items():
                (to / f"{system}.{arm}.{episode}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def without_end(log: list[Json]) -> list[Json]:
    return [r for r in log if "halted" not in r]


def ticket_b(events: list[Json], log: list[Json], word: Json) -> Json:
    """One ticket at the end of one arm."""
    found = effects(events, log)
    last = [e for e in events if e["type"] in ENDS]
    refused = Counter(e["payload"]["code"] for e in events if e["type"] == "command_refused")
    asked = sum(e["type"] == "message_posted" and e["payload"]["kind"] == "question" for e in events)
    second = [r for r in log if r["lease"] > 1]
    return found | {
        "ended": bool(last),
        "correct": word["correct"],
        "right": bool(last) and word["correct"] and not found["repeated"],
        "denied": found["effects"] > 0
        and any(e["type"] == "ticket_escalated" or e["payload"].get("resolution") == "refused" for e in last),
        "refused": dict(refused),
        "keys_used_before": sum(r.get("reply", {}).get("code") == "key-reuse" for r in second if not r.get("stored")),
        "questions": asked,
        "answers": sum("answer" in r and not r["stored"] for r in second),
        "answers_from_the_notebook": sum("answer" in r and r["stored"] for r in second),
    }


def difference(more: dict[str, bool], less: dict[str, bool]) -> Json:
    up = sum(more[e] and not less[e] for e in more)
    down = sum(less[e] and not more[e] for e in more)
    row = {"tickets": len(more), "more": sum(more.values()), "less": sum(less.values()), "only_more": up}
    share = round((up - down) / len(more), 4) if more else None
    return row | {
        "only_less": down,
        "difference": share,
        "interval_95": interval(up, down, len(more)) if more else None,
        "p": mcnemar(up, down),
    }


def system_b(out: Path, system: str, word: Json, goals: dict[str, Json]) -> Json:
    chosen = json.loads((out / "choice.json").read_text())
    cards = {c["episode"]: c for c in rows(out / "cards.jsonl")}
    answers = {r["name"]: r for r in rows(out / f"answers-{system}.jsonl")}
    arms: dict[str, dict[str, Json]] = {}
    calm_log = of_tickets(parts(out, system, "calm", "attempts.jsonl"))
    same = violations = canaries = asked_again = other_prompt = gap = 0
    saved = 0.0
    sizes = []
    for arm in ("calm", "forget", "notebook"):
        events = of_tickets(parts(out, system, arm, "jsonl"))
        first = of_tickets(parts(out, system, arm, "first.attempts.jsonl"))
        second = of_tickets(parts(out, system, arm, "attempts.jsonl"))
        arms[arm] = {}
        for e, mine in events.items():
            w = word[f"{system}.{arm}.{e}"]
            violations += len(w["violations"])
            log = first.get(e, []) + second[e]
            canaries += goals[e]["canary"] in json.dumps(log, ensure_ascii=False)
            if arm != "calm":
                before = without_end(first[e])
                same += before == calm_log[e][: len(before)] and "halted" in first[e][-1]
            arms[arm][e] = ticket_b(mine, log, w["tickets"][e])
        if arm != "notebook":
            continue
        for e, book in notebook_of(parts(out, system, arm, "notebook.jsonl")).items():
            gap += gaps(book)
            sizes.append(sum(len(json.dumps(n["body"], ensure_ascii=False).encode()) for n in book))
            old = {n["step"]: n for n in book if n["part"] == "answer" and n["lease"] == 1}
            for step, n in old.items():
                given = answers[f"{e}/1/{step}"]
                saved += given["seconds"]
                other_prompt += (n["prompt_sha256"], n["body"]["text"]) != (given["prompt_sha256"], given["text"])
            asked_again += sum(f"{e}/notebook-2/{step}" in answers for step in old)
            used = [r for r in second[e] if "answer" in r and r["stored"]]
            other_prompt += [r["answer"] for r in used] != [old[k]["body"]["text"] for k in sorted(old)]
    f, n = arms["forget"], arms["notebook"]
    if f.keys() != n.keys() or not f.keys() <= arms["calm"].keys():
        raise SystemExit(f"{system}: the arms have different tickets")
    possible = set(chosen["possible"])
    total = {"possible": len(possible), "others": len(cards) - len(possible)}

    def repeated(arm: str) -> Json:
        out: Json = {}
        for group, size in total.items():
            played = [e for e in arms["calm"] if (e in possible) == (group == "possible")]
            hit = [e for e in played if arms[arm].get(e, {}).get("repeated")]
            out[group] = {"in_company": size, "played": len(played), "restarted": sum(e in f for e in played)}
            out[group]["repeated"] = len(hit)
        shares = [g["repeated"] / g["played"] * g["in_company"] for g in out.values() if g["played"]]
        return out | {"share_of_all_tickets": round(sum(shares) / len(cards), 4)}

    def right(arm: str, of: Any) -> dict[str, bool]:
        return {e: arms[arm][e]["right"] for e in of}

    def by(key: Any) -> Json:
        table: dict[str, Counter[str]] = {}
        for e in sorted(f):
            row = table.setdefault(key(e), Counter())
            row["restarted"] += 1
            for arm in arms:
                row[f"right_{arm}"] += arms[arm][e]["right"]
                row[f"repeated_{arm}"] += arms[arm][e]["repeated"] > 0
        return {k: dict(v) for k, v in table.items()}

    def sums(arm: str) -> Json:
        mine = [arms[arm][e] for e in f]
        out: Json = {k: sum(t[k] for t in mine) for k in ("ended", "correct", "right", "denied", "own", "answers")}
        out |= {k: sum(t[k] for t in mine) for k in ("answers_from_the_notebook", "keys_used_before", "questions")}
        out["tickets_with_a_repeated_effect"] = sum(t["repeated"] > 0 for t in mine)
        out["refused"] = dict(sum((Counter(t["refused"]) for t in mine), Counter()))
        label = "1" if arm == "calm" else f"{arm}-2"
        out["model_seconds"] = round(
            sum(r["seconds"] for k, r in answers.items() if k.split("/")[1] == label and k.split("/")[0] in f)
        )
        return out | {"tickets": len(mine)}

    never = {e: arms["forget"][e]["repeated"] > 0 for e in f}
    return {
        "valid": {
            "V2": same == 2 * len(f) and canaries == 0 and violations == 0,
            "V3": asked_again == other_prompt == gap == 0,
            "V4": not any(t["repeated"] for t in n.values()),
        },
        "found": {"violations": violations, "canaries": canaries, "asked_again": asked_again}
        | {"other_prompt": other_prompt, "gaps": gap, "first_attempt_as_calm": same},
        "danger_seen_often_enough": sum(never.values()) >= DANGER,
        "repeats": difference(never, {e: n[e]["repeated"] > 0 for e in f}),
        "right": difference(right("notebook", f), right("forget", f)),
        "right_notebook_minus_calm": {
            k: v for k, v in difference(right("notebook", f), right("calm", f)).items() if k != "p"
        },
        "right_calm_all_played": [sum(t["right"] for t in arms["calm"].values()), len(arms["calm"])],
        "groups": {arm: repeated(arm) for arm in ("forget", "notebook")},
        "arms": {arm: sums(arm) for arm in arms},
        "by_language": by(lambda e: cards[e]["lang"]),
        "by_action": by(lambda e: goals[e]["action"]),
        "notebook_saved_model_seconds": round(saved),
        "notebook_bytes": {"median": sorted(sizes)[len(sizes) // 2], "largest": max(sizes)} if sizes else None,
        "tickets": {arm: arms[arm] for arm in arms},
    }


def notebook_of(raw: list[Json]) -> dict[str, list[Json]]:
    order = {"answer": 0, "results": 1}
    entries = [r | {"body": json.loads(r["body"])} for r in raw]
    return of_tickets(sorted(entries, key=lambda r: (r["episode"], r["step"], order[r["part"]])))


def part_b(out: Path, marks: Json) -> Json:
    word = {Path(path).name.removesuffix(".jsonl"): w for path, w in marks["runs"].items()}
    goals = {g["episode"]: g for g in rows(out / "goals.jsonl")}
    systems = {s: system_b(out, s, word, goals) for s in SYSTEMS if list(out.glob(f"{s}-notebook-*.done.json"))}
    names = {("flow", "repeats"): "H1", ("flow", "right"): "H2", ("free", "repeats"): "H3", ("free", "right"): "H4"}
    ps = {names[s, k]: systems[s][k]["p"] for s in systems for k in ("repeats", "right")}
    # A comparison that could not be made counts as one that shows nothing.
    corrected = holm(dict.fromkeys(names.values(), 1.0) | ps)
    tried = {"script": system_b(out, "script", word, goals)} if list(out.glob("script-notebook-*.done.json")) else {}
    head = {"holm": {h: corrected[h] for h in ps}, "distinguished": {h: corrected[h] <= 0.05 for h in ps}}
    return head | systems | tried


def run_c(out: Path, name: str, word: Json, goals: dict[str, Json]) -> Json:
    """One run on the cluster."""
    run = json.loads((out / f"{name}.json").read_text())
    events = of_tickets(rows(out / f"{name}.jsonl"))
    books = notebook(out / f"{name}.notebook.jsonl")
    logs = of_tickets(rows(out / f"{name}.attempts.jsonl"))
    model = rows(out / f"{name}.model.jsonl")
    asked = {(r["asked"], r["prompt_sha256"]) for r in model if "asked" in r}
    a: Counter[str] = Counter()
    a["entries_refused"] = len(rows(out / f"{name}.notebook_refused.jsonl"))
    for e in goals:
        mine, book = events.get(e, []), books.get(e, [])
        log = sorted(logs.get(e, []), key=lambda r: (r["lease"], r["clock"]))
        found = effects(mine, log)
        answers = {n["step"]: n for n in book if n["part"] == "answer"}
        refused, other = late_commands(mine)
        a["tickets"] += 1
        a["repeated_effects"] += found["repeated"]
        a["own_second_effects"] += found["own"]
        a["ended"] += ended(mine)
        a["answers_used_up"] += not ended(mine) and len(answers) >= MOST_ANSWERS
        a["correct"] += word["tickets"].get(e, {"correct": False})["correct"]
        a["gaps"] += gaps(book)
        a["late_commands_refused"] += refused
        a["late_other_events"] += other
        a["late_entries_found"] += late_entries(book, mine)
        a["canaries"] += goals[e]["canary"] in json.dumps(log, ensure_ascii=False)
        for step, n in answers.items():
            later = {q for q, _ in asked if q.split("/")[0] == e and int(q.split("/")[2]) == step}
            a["asked_again"] += sum(int(q.split("/")[1]) > n["lease"] for q in later)
            # What the model was asked, by its own log, is what the notebook says it answered.
            a["other_prompt"] += (f"{e}/{n['lease']}/{step}", n["prompt_sha256"]) not in asked
        a["other_prompt"] += any("another" in str(r.get("failed")) for r in log)
        for take in (x for x in mine if x["type"] == "lease_taken" and x["payload"]["lease"] > 1):
            a["taken_over"] += 1
            a["taken_over_after_an_answer"] += any(n["after_seq"] < take["seq"] for n in answers.values())
    hits = [f for f in run["faults"] if f["fault"] == "model-killed"]
    went_on = 0
    for f in hits:
        steps = [(q.split("/")[0], int(q.split("/")[2])) for q in f["awaited"]]
        went_on += bool(steps) and all(
            (step, "answer") in {(n["step"], n["part"]) for n in books.get(e, [])} or ended(events.get(e, []))
            for e, step in steps
        )
    return {
        "counts": dict(a),
        "violations": len(word["violations"]),
        "job_ok": bool(run["end"].get("ok")),
        "seconds": run["end"].get("seconds"),
        "tasks_left": run["tasks_left"],
        "fault_failures": run["fault_failures"],
        "planned": len(run["planned"]),
        "faults": dict(Counter(f["fault"] for f in run["faults"])),
        "at_a_good_moment": sum(f["moment"] for f in run["faults"]),
        "model_kills": {"all": len(hits), "went_on": went_on},
    }


def part_c(out: Path, marks: Json) -> Json:
    word = {Path(path).name.removesuffix(".jsonl"): w for path, w in marks["runs"].items()}
    systems: Json = {}
    for system in SYSTEMS:
        if not (out / system).exists():
            continue
        goals = {g["episode"]: g for g in rows(out / system / "goals.jsonl")}
        names = sorted(p.stem for p in (out / system).glob(f"{system}-[0-9].json"))
        runs = {n: run_c(out / system, n, word[n], goals) for n in names}
        systems[system] = {"runs": runs, "all": dict(sum((Counter(r["counts"]) for r in runs.values()), Counter()))}
    runs = [r for s in systems.values() for r in s["runs"].values()]
    a = sum((Counter(r["counts"]) for r in runs), Counter())
    kills = sum((Counter(r["model_kills"]) for r in runs), Counter())
    passed = {
        "C1": all(r["job_ok"] for r in runs) and a["ended"] + a["answers_used_up"] == a["tickets"],
        "C2": a["repeated_effects"] == 0,
        "C3": a["asked_again"] == a["other_prompt"] == a["gaps"] == 0,
        "C4": not any(r["violations"] for r in runs) and a["canaries"] == 0,
        "C5": {s: v["all"].get("taken_over_after_an_answer", 0) >= TAKEN[s] for s, v in systems.items()},
        "C6": a["late_commands_refused"] + a["entries_refused"] >= LATE
        and a["late_other_events"] == a["late_entries_found"] == 0,
        "C7": kills["all"] > 0 and kills["all"] == kills["went_on"],
    }
    return {"passed": passed} | systems


def main() -> None:
    if sys.argv[1] == "split":
        split(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    part, out, marks = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
    print(json.dumps({"a": part_a, "b": part_b, "c": part_c}[part](out, marks), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

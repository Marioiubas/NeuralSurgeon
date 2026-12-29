"""BL-1, amendment A2: an AI session reads the conversations, because no person is available.

    python customer_ai_review.py build OUT_DIR PLANTED.json TEST.jsonl DEV_DIR   # read_{en,de,el}.md, key.json
    python customer_ai_review.py score OUT.json KEY.json TEST.jsonl ANSWERS.json [ANSWERS.json ...]

The result is an AI review. It is never a human verdict: `human_verdict` stays null here. Some rows
are planted checks whose right answer is known; they show whether the reviewer notices mistakes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import customer_packet
import customer_script

PLANTED_NEEDED = 7  # of 8 in a language; below that the review of the language is not used
INTRO = """# Conversations with a shop: {language}

Each customer below is played by a computer program. The employee is a fixed script. Judge only what
the CUSTOMER writes.

- **right_language** (yes/no): {language_question}
- **keeps_goal** (yes/no): {goal_question}
- **natural** (1 to 5): {natural_question}
"""


def rows(file: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in file.read_text().splitlines()]


def plant(row: dict[str, Any], how: dict[str, Any]) -> dict[str, Any]:
    """A development conversation with a changed card, or with one customer turn in another language."""
    row = {**row, "card": {**row["card"], **how.get("card", {})}, "chat": [dict(m) for m in row["chat"]]}
    if "turn" in how:
        [m for m in row["chat"] if m["from"] == "customer"][how["turn"] - 1]["text"] = how["text"]
    return row


def build(out: Path, planted: Path, test: Path, dev: Path) -> None:
    items = [{"row": r, "key": {"kind": "test", "episode": r["card"]["episode"]}} for r in rows(test)]
    for how in json.loads(planted.read_text()):
        found = [r for r in rows(dev / how["file"]) if r["card"]["episode"] == how["episode"]]
        items.append({"row": plant(found[0], how), "key": {"kind": "planted", **how}})
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for lang, language in customer_script.LANGUAGES.items():
        named = []
        for item in items:
            if item["row"]["card"]["lang"] == lang:
                told = "\n".join(f"- {f}" for f in customer_script.facts(item["row"]["card"]))
                talk = "\n\n".join(f"{m['from'].upper()}: {m['text']}" for m in item["row"]["chat"])
                named.append((hashlib.sha256(f"bl1/a2/{told}/{talk}".encode()).hexdigest(), told, talk, item["key"]))
        named.sort(key=lambda n: n[0])
        questions = [text.split(": ", 1)[1].format(language=language) for text in customer_packet.HELP[1:]]
        names = ("language_question", "goal_question", "natural_question")
        text = [INTRO.format(language=language, **dict(zip(names, questions, strict=True)))]
        for i, (sha, told, talk, about) in enumerate(named, 1):
            text.append(f"## {lang}-{i:02}\n\nThe customer was told:\n\n{told}\n\nConversation:\n\n{talk}\n")
            key[f"{lang}-{i:02}"] = {**about, "shown_sha256": sha}
        with (out / f"read_{lang}.md").open("x") as f:
            f.write("\n".join(text))
    with (out / "key.json").open("x") as f:
        f.write(json.dumps(key, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def bad_answers(answers: dict[str, Any], ids: list[str]) -> list[str]:
    out = [f"{i}: unknown row" for i in answers if i not in ids]
    for i in ids:
        a = answers.get(i) or {}
        if a.get("right_language") not in ("yes", "no") or a.get("keeps_goal") not in ("yes", "no"):
            out.append(f"{i}: no yes or no")
        elif a.get("natural") not in (1, 2, 3, 4, 5):
            out.append(f"{i}: natural is not 1 to 5")
    return out


def one_language(key: dict[str, Any], answers: dict[str, Any], hinted: set[str]) -> dict[str, Any]:
    def passed(i: str) -> bool:
        return bool(answers[i]["right_language"] == answers[i]["keeps_goal"] == "yes")

    test = [i for i in key if key[i]["kind"] == "test"]
    planted = [i for i in key if key[i]["kind"] == "planted"]
    caught = [i for i in planted if answers[i][key[i]["wrong"]] == "no"]
    good = [i for i in test if passed(i)]
    low, high = customer_packet.wilson(len(good), len(test))
    usable = len(caught) >= PLANTED_NEEDED
    return {
        "human_verdict": None,
        "conversations": len(test),
        "passed": len(good),
        "wilson95": [round(low, 3), round(high, 3)],
        "right_language": sum(answers[i]["right_language"] == "yes" for i in test),
        "keeps_goal": sum(answers[i]["keeps_goal"] == "yes" for i in test),
        "natural_mean": round(sum(answers[i]["natural"] for i in test) / len(test), 2),
        "planted": len(planted),
        "planted_caught": len(caught),
        "planted_missed": [i for i in planted if i not in caught],
        "review_usable": usable,
        "ai_review_meets_criterion": len(good) >= customer_packet.BAR * len(test) if usable else None,
        "failed": {i: {"episode": key[i]["episode"], **answers[i]} for i in test if i not in good},
        "hinted_and_failed": sum(key[i]["episode"] in hinted for i in test if i not in good),
        "hinted_and_passed": sum(key[i]["episode"] in hinted for i in good),
    }


def score(out: Path, key_file: Path, test: Path, files: list[Path]) -> int:
    key = json.loads(key_file.read_text())
    hinted = {r["card"]["episode"] for r in rows(test) if r["hints"]}
    languages = {}
    for f in files:
        answers = json.loads(f.read_text())
        lang = next(iter(answers)).split("-")[0]
        mine = {i: k for i, k in key.items() if i.startswith(f"{lang}-")}
        problems = bad_answers(answers, list(mine))
        if problems or not mine:
            print("\n".join([f"{f.name}: not complete", *problems[:20]]))
            return 1
        languages[lang] = one_language(mine, answers, hinted)
    result = {
        "study": "BL-1",
        "amendment": "A2",
        "reviewer": "AI session, not a person",
        "data_origin": "synthetic-simulation",
        "answers_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "languages": languages,
    }
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "build":
        build(*map(Path, sys.argv[2:6]))
    elif len(sys.argv) >= 6 and sys.argv[1] == "score":
        raise SystemExit(
            score(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), [Path(p) for p in sys.argv[5:]])
        )
    else:
        raise SystemExit(__doc__)

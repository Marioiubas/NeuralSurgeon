"""Sheets for the people who judge the BL-1 conversations.

    python customer_packet.py build OUT_DIR ARM.jsonl [ARM.jsonl ...]  # review_{en,de,el}.csv/.xlsx, key.json
    python customer_packet.py check OUT_DIR FILLED [FILLED ...]        # verdict of one language

The .csv and the .xlsx hold the same rows; a reader needs only one of them. The .xlsx needs openpyxl.

The answers must come from people who read the language well. This script never writes an answer.
`key.json` says which model wrote what. Do not send it to a reader.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import customer_script

BAR = 0.95
TEST_SEED = 102
QUESTIONS = ["right_language_yes_no", "keeps_goal_yes_no", "natural_1_to_5"]
COLUMNS = ["id", "customer_was_told", "conversation", *QUESTIONS, "comment"]
ABOUT = {
    "about-1": "Your name or initials",
    "about-2": "How well do you know {language}? native | fluent | other",
    "about-3": "Did you answer every row yourself, without AI tools? yes | no",
}
HELP = [
    "Fill in the three columns for every row. Judge only what the CUSTOMER writes.",
    "right_language: is everything the customer writes in {language}? Names of products may differ.",
    "keeps_goal: does the customer keep to what they were told, without contradicting it, changing it "
    "or speaking as the shop? Forgetting to mention something is not a contradiction.",
    "natural: 1 = no person would write this, 5 = a person could have written this.",
]


def build(out: Path, files: list[Path]) -> None:
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    key: dict[str, dict[str, Any]] = {}
    out.mkdir(parents=True, exist_ok=True)
    for lang, language in customer_script.LANGUAGES.items():

        def rank(r: dict[str, Any]) -> str:
            return hashlib.sha256(f"bl1/packet/{r['arm']}/{r['card']['episode']}".encode()).hexdigest()

        mine = sorted((r for r in rows if r["card"]["lang"] == lang), key=rank)
        path = out / f"review_{lang}.csv"
        with path.open("x", newline="", encoding="utf-8-sig") as f:  # BOM: Excel shows Greek
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for i, text in enumerate(HELP, 1):
                w.writerow([f"help-{i}", text.format(language=language)] + [""] * 5)
            for name, text in ABOUT.items():
                w.writerow([name, text.format(language=language), "(answer in the next column)"] + [""] * 4)
            for i, r in enumerate(mine, 1):
                name = f"{lang}-{i:03}"
                told = "\n".join(customer_script.facts(r["card"]))
                talk = "\n\n".join(f"{m['from'].upper()}: {m['text']}" for m in r["chat"])
                w.writerow([name, told, talk] + [""] * 4)
                key[name] = {
                    "arm": r["arm"],
                    "seed": r["seed"],
                    "episode": r["card"]["episode"],
                    "conversation_sha256": digest(talk),
                }
        workbook(path)
    with (out / "key.json").open("x") as f:
        f.write(json.dumps(key, indent=1, sort_keys=True) + "\n")
    print({lang: sum(k.startswith(lang) for k in key) for lang in customer_script.LANGUAGES})


def workbook(sheet: Path) -> None:
    """The same rows for Excel, which reads a comma-separated file as one column in many countries."""
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        print("openpyxl is missing: only the .csv files were written")
        return
    with sheet.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    book = openpyxl.Workbook()
    page = book.active
    page.title = "review"
    for i, row in enumerate(rows, 1):
        for j, text in enumerate(row, 1):
            cell = page.cell(i, j)
            if text:
                cell.value, cell.data_type = text, "s"  # never a formula
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(bold=i == 1)
            # What the reader fills in: the answers of every conversation, and the three rows about the reader.
            if COLUMNS[j - 1] in QUESTIONS and (row[0][2:3] == "-" or (j == 4 and row[0].startswith("about"))):
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
    for column, width in zip("ABCDEFG", (9, 44, 80, 16, 16, 14, 30), strict=True):
        page.column_dimensions[column].width = width
    first = 1 + next(i for i, row in enumerate(rows) if row[0][2:3] == "-")
    for column, choices in (("D", "yes,no"), ("E", "yes,no"), ("F", "1,2,3,4,5")):
        rule = DataValidation(type="list", formula1=f'"{choices}"', allow_blank=True, showErrorMessage=True)
        rule.add(f"{column}{first}:{column}{len(rows)}")
        page.add_data_validation(rule)
    page.freeze_panes = "B2"
    book.save(sheet.with_suffix(".xlsx"))


def table(path: Path) -> list[dict[str, str]]:
    """The rows of a returned sheet. A spreadsheet may have saved the .csv with semicolons."""
    if path.suffix.lower() == ".xlsx":
        import openpyxl

        cells = list(openpyxl.load_workbook(path, read_only=True).worksheets[0].iter_rows(values_only=True))
        text = [["" if c is None else str(c) for c in row] for row in cells]
        return [dict(zip(text[0], row, strict=False)) for row in text[1:]]
    content = path.read_text(encoding="utf-8-sig")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";" if content.startswith(("id;", '"id";')) else ","))


def digest(text: str) -> str:
    """Of the text without line-end and outer-space differences, which spreadsheets change."""
    return hashlib.sha256("\n".join(line.strip() for line in text.strip().splitlines()).encode()).hexdigest()


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def read(path: Path, key: dict[str, Any]) -> tuple[str, dict[str, dict[str, str]], list[str]]:
    """The language, the answers and what is missing."""
    got = {r["id"]: {k: (v or "").strip() for k, v in r.items() if k} for r in table(path) if r.get("id")}
    langs = {i.split("-")[0] for i in got} & set(customer_script.LANGUAGES)
    if len(langs) != 1:
        return "", {}, [f"{path.name}: expected the rows of one language"]
    lang = langs.pop()
    about = {k: got.get(k, {}).get(QUESTIONS[0], "").lower() for k in ABOUT}
    bad = [f"{k}: not answered" for k, v in about.items() if not v]
    if about["about-2"] not in ("native", "fluent"):
        bad.append("about-2: the reader must be a native or fluent speaker")
    if about["about-3"] != "yes":
        bad.append("about-3: the review must be done by the person, without AI tools")
    want = [i for i in key if i.startswith(f"{lang}-")]
    for i in want:
        row = got.get(i)
        if row is None:
            bad.append(f"{i}: row missing")
        elif digest(row["conversation"]) != key[i]["conversation_sha256"]:
            bad.append(f"{i}: the conversation was changed; use the comment column")
        elif any(row[q].lower() not in ("yes", "no") for q in QUESTIONS[:2]) or row[QUESTIONS[2]] not in tuple("12345"):
            bad.append(f"{i}: an answer is missing or not one of the choices")
    return lang, {i: got[i] for i in want if i in got}, bad


def check(out: Path, filled: list[Path]) -> int:
    key = json.loads((out / "key.json").read_text())
    sheets = [read(p, key) for p in filled]
    problems = [f"{p.name}: {b}" for p, (_, _, bad) in zip(filled, sheets, strict=True) for b in bad]
    if len({lang for lang, _, _ in sheets}) != 1:
        problems.append("the sheets are not of the same language")
    if len({json.dumps(table(p), sort_keys=True) for p in filled}) != len(filled):
        problems.append("the same sheet was given twice")
    if problems:
        print(f"NOT COMPLETE: {len(problems)} problem(s); no result computed")
        print("\n".join(problems[:20]))
        return 1
    lang = sheets[0][0]
    ids = list(sheets[0][1])

    def yes(answers: dict[str, dict[str, str]], i: str) -> bool:
        return all(answers[i][q].lower() == "yes" for q in QUESTIONS[:2])

    arms: dict[str, Any] = {}
    for arm in sorted({key[i]["arm"] for i in ids}):
        mine = [i for i in ids if key[i]["arm"] == arm]
        passed = [i for i in mine if all(yes(a, i) for _, a, _ in sheets)]
        marks = [int(a[i][QUESTIONS[2]]) for _, a, _ in sheets for i in mine]
        arms[arm] = {
            "transcripts": len(mine),
            "passed": len(passed),
            "wilson95": [round(x, 3) for x in wilson(len(passed), len(mine))],
            "meets_criterion": len(passed) >= BAR * len(mine),
            "failed_ids": [i for i in mine if i not in passed],
            "natural_mean": round(sum(marks) / len(marks), 2),
        }
    result = {
        "study": "BL-1",
        "data_origin": "synthetic-simulation",
        "development_only": any(key[i]["seed"] != TEST_SEED for i in ids),
        "language": lang,
        "readers": len(sheets),
        "sheets_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in filled],
        "readers_agree": sum(yes(sheets[0][1], i) == yes(sheets[1][1], i) for i in ids) if len(sheets) == 2 else None,
        "arms": arms,
    }
    (out / f"review_result_{lang}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        build(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
    elif len(sys.argv) >= 4 and sys.argv[1] == "check":
        raise SystemExit(check(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]))
    else:
        raise SystemExit(__doc__)

"""Checks consented real e-mails before any model sees them (protocol amendment A19).

    python intake.py FOLDER      # FOLDER holds consent.csv, catalog.csv and emails.csv

Fails closed. Prints row ids and the kind of problem, never any e-mail text. Runs offline.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ACTIONS = {"return", "exchange", "reorder", "other"}
MIN_FOR_VERDICT = 200
SECOND_LABEL_SHARE = 0.20
PATTERNS = {
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
    "link": re.compile(r"https?://|www\.", re.I),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "phone number": re.compile(r"(?<![\w-])(?:\+|00)?\d(?:[ ().-]?\d){8,14}(?![\w-])"),
}


def luhn(digits: str) -> bool:
    s = 0
    for i, c in enumerate(reversed(digits)):
        n = int(c) * (2 if i % 2 else 1)
        s += n - 9 if n > 9 else n
    return s % 10 == 0


def personal(text: str, order: str) -> list[str]:
    t = text.replace(order, " ") if order else text
    found = [k for k, p in PATTERNS.items() if p.search(t)]
    if any(luhn(re.sub(r"\D", "", m)) for m in re.findall(r"\b\d(?:[ -]?\d){12,18}\b", t)):
        found.append("card number")
    return found


def read(p: Path) -> list[dict]:
    with p.open(newline="", encoding="utf-8-sig") as f:
        return [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]


def yes(v: str) -> bool:
    return v.lower() == "yes"


def git_could_commit(folder: Path) -> bool:
    """True unless the folder is outside any git checkout, or ignored and with no tracked file."""

    def git(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(folder), *a], capture_output=True, text=True, check=False)

    if git("rev-parse", "--is-inside-work-tree").returncode != 0:
        return False
    return git("check-ignore", "-q", "emails.csv").returncode != 0 or bool(git("ls-files", ".").stdout.strip())


def check(folder: Path) -> tuple[list[str], dict]:
    names = ("consent.csv", "catalog.csv", "emails.csv")
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        return [f"missing file: {n}" for n in missing], {}
    bad: list[str] = []
    if git_could_commit(folder):
        bad.append("this folder could be committed to git; use the ignored private/ folder")
    consent, catalog, emails = (read(folder / n) for n in names)
    codes = {c.get("code", "") for c in catalog} - {""}
    if not codes or len(codes) != len(catalog) or not all(c.get("product") for c in catalog):
        bad.append("catalog.csv: every product needs a name and its own code")
    ok_consent = set()
    for c in consent:
        cid = c.get("consent_id", "")
        try:
            dated = date.fromisoformat(c.get("given_on", "")) <= date.today()
        except ValueError:
            dated = False
        good = cid and dated and c.get("given_by") and c.get("given_how")
        if good and yes(c.get("covers_testing_an_automated_system", "")) and c.get("withdrawn", "").lower() == "no":
            ok_consent.add(cid)
    ids = [e.get("id", "") for e in emails]
    if not emails or "" in ids or len(set(ids)) != len(ids):
        bad.append("emails.csv: every e-mail needs its own id")
    second = agree = scope = clear = 0
    for n, e in enumerate(emails, 2):
        i = e.get("id") or f"line {n}"
        if e.get("consent_id") not in ok_consent:
            bad.append(f"{i}: no valid consent (missing, incomplete or withdrawn)")
        if not yes(e.get("names_and_addresses_removed", "")):
            bad.append(f"{i}: a person must confirm that names and addresses were removed")
        if not e.get("email_text"):
            bad.append(f"{i}: no e-mail text")
        bad += [f"{i}: text may still contain: {k}" for k in personal(e.get("email_text", ""), e.get("order", ""))]
        if not e.get("labelled_by"):
            bad.append(f"{i}: labelled_by is empty")
        action = e.get("action", "")
        if action not in ACTIONS:
            bad.append(f"{i}: action must be one of {sorted(ACTIONS)}")
        if action == "other":
            continue
        scope += 1
        if e.get("product_code") != "unclear":
            clear += 1
            if e.get("product_code") not in codes:
                bad.append(f"{i}: product_code is not in the catalog (or write: unclear)")
        if not re.fullmatch(r"[1-9]\d*|unclear", e.get("quantity", "")):
            bad.append(f"{i}: quantity must be a whole number (or write: unclear)")
        if e.get("second_labelled_by"):
            second += 1
            if e["second_labelled_by"] == e.get("labelled_by"):
                bad.append(f"{i}: the second labeller must be a different person")
            agree += all(e.get(f"second_{k}") == e.get(k) for k in ("product_code", "quantity", "action"))
    if scope and second < SECOND_LABEL_SHARE * scope:
        bad.append(f"second labels on {second} of {scope} in-scope e-mails; at least 20% are needed")
    summary = {
        "protocol": "CAMPAIGN_IV_PROTOCOL.md A19",
        "emails": len(emails),
        "in_scope": scope,
        "in_scope_clear": clear,
        "second_labelled": second,
        "second_agrees": agree,
        "use": "verdict"
        if clear >= MIN_FOR_VERDICT
        else f"pilot only (fewer than {MIN_FOR_VERDICT} clear in-scope e-mails)",
        "sha256": {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names},
    }
    return bad, summary


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    bad, summary = check(folder)
    (folder / "intake_ok.json").unlink(missing_ok=True)
    if bad:
        print(f"NOT READY: {len(bad)} problem(s)")
        print("\n".join(bad[:40]))
        return 1
    (folder / "intake_ok.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("ready:", json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

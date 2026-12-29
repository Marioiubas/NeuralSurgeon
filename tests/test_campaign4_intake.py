"""The A18 and A19 checkers must fail closed. Placeholder strings only: no e-mails or reviews are invented."""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
C4 = ROOT / "experiments" / "campaign4"
PACKET_DIR = ROOT / "benchmarks" / "open_models" / "campaign4" / "greek_review"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"c4_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


intake = load(C4 / "real_email" / "intake.py")
packet = load(C4 / "greek_review" / "packet.py")


def write(p: Path, rows: list[dict]) -> None:
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def folder(tmp_path: Path, email: dict | None = None, consent: dict | None = None) -> Path:
    c = {
        "consent_id": "c1",
        "given_by": "placeholder",
        "given_how": "placeholder",
        "given_on": "2026-01-02",
        "covers_testing_an_automated_system": "yes",
        "withdrawn": "no",
    }
    e = {
        "id": "e1",
        "consent_id": "c1",
        "names_and_addresses_removed": "yes",
        "email_text": "PLACEHOLDER order 1234567890",
        "order": "1234567890",
        "product_code": "P1",
        "quantity": "2",
        "action": "return",
        "labelled_by": "a",
        "second_product_code": "P1",
        "second_quantity": "2",
        "second_action": "return",
        "second_labelled_by": "b",
    }
    write(tmp_path / "consent.csv", [c | (consent or {})])
    write(tmp_path / "catalog.csv", [{"product": "placeholder", "code": "P1"}])
    write(tmp_path / "emails.csv", [e | (email or {})])
    return tmp_path


def test_intake_accepts_a_complete_folder(tmp_path):
    bad, summary = intake.check(folder(tmp_path))
    assert bad == []
    assert summary["in_scope_clear"] == 1
    assert summary["use"].startswith("pilot only")


@pytest.mark.parametrize(
    ("email", "consent", "expected"),
    [
        ({}, {"withdrawn": "yes"}, "no valid consent"),
        ({}, {"covers_testing_an_automated_system": ""}, "no valid consent"),
        ({}, {"given_on": "2999-01-01"}, "no valid consent"),
        ({"consent_id": "c2"}, {}, "no valid consent"),
        ({"names_and_addresses_removed": ""}, {}, "names and addresses"),
        ({"email_text": "x a.b@example.com"}, {}, "e-mail address"),
        ({"email_text": "x +30 210 555 0123"}, {}, "phone number"),
        ({"email_text": "x 4111 1111 1111 1111"}, {}, "card number"),
        ({"email_text": "x GR16 0110 1250 0000 0001 2300 695"}, {}, "IBAN"),
        ({"email_text": "x https://example.com/t"}, {}, "link"),
        ({"product_code": "P9"}, {}, "not in the catalog"),
        ({"labelled_by": ""}, {}, "labelled_by"),
        ({"second_labelled_by": "a"}, {}, "different person"),
        ({"second_labelled_by": ""}, {}, "at least 20%"),
    ],
)
def test_intake_fails_closed(tmp_path, email, consent, expected):
    bad, _ = intake.check(folder(tmp_path, email, consent))
    assert any(expected in b for b in bad), bad


def test_intake_never_prints_the_text(tmp_path):
    bad, summary = intake.check(folder(tmp_path, {"email_text": "SECRETWORD a.b@example.com"}))
    assert "SECRETWORD" not in "\n".join(bad) + json.dumps(summary)
    assert "example.com" not in "\n".join(bad)


def test_intake_refuses_a_folder_git_could_commit(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    d = tmp_path / "mail"
    d.mkdir()
    folder(d)
    assert any("committed to git" in b for b in intake.check(d)[0])
    (tmp_path / ".gitignore").write_text("mail/\n")
    assert intake.check(d)[0] == []


def test_private_folder_is_ignored_by_this_repository():
    assert "private/" in (ROOT / ".gitignore").read_text().splitlines()


def test_committed_greek_packet_is_blank_and_refused(capsys):
    with (PACKET_DIR / "greek_review.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    want = {r["id"] for r in json.loads((PACKET_DIR / "intended.json").read_text())}
    assert {r["id"] for r in rows} == want | {"about-1", "about-2", "about-3"}
    assert not any(r[k] for r in rows for k in ("answer", "natural_greek_yes_no", "correction", "comment"))
    assert packet.check(PACKET_DIR, PACKET_DIR / "greek_review.csv") == 1
    assert "no result computed" in capsys.readouterr().out

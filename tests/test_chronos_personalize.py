"""Faults T8 and T9 found from outside, by the Chronos session, in `personalize`."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from test_personalize_phase0 import lora_retrieval

from neuralsurgeon.personalize import Deployments, Registry, VerifiedPromotion, promotion

# ------------------------------------------------------------------ T8


def test_t8_an_interrupted_artifact_copy_can_be_repeated(tmp_path, monkeypatch):
    import shutil

    from neuralsurgeon.personalize.registry import Registry

    src = tmp_path / "a.bin"
    src.write_bytes(b"x" * 1000)

    def killed(s, d, **k):
        Path(d).write_bytes(b"x" * 10)
        raise KeyboardInterrupt

    reg = Registry(tmp_path / "reg")
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "copyfile", killed)
        with pytest.raises(KeyboardInterrupt):
            reg.add_artifact(src)
    assert reg.artifact_path(reg.add_artifact(src)).read_bytes() == src.read_bytes()


KILLED = """import os, shutil, signal, sys
from pathlib import Path
from neuralsurgeon.personalize.registry import Registry
def copyfile(s, d, **k):
    Path(d).write_bytes(b'x' * 10)
    os.kill(os.getpid(), signal.SIGKILL)
shutil.copyfile = copyfile
Registry(sys.argv[1]).add_artifact(sys.argv[2])
"""


@pytest.mark.skipif(os.name == "nt", reason="needs SIGKILL")
def test_t8_after_a_real_kill_no_half_copy_has_the_final_name(tmp_path):
    src = tmp_path / "a.bin"
    src.write_bytes(b"x" * 1000)
    p = subprocess.run([sys.executable, "-c", KILLED, str(tmp_path / "reg"), str(src)])
    assert p.returncode == -signal.SIGKILL
    assert all(f.name.endswith(".tmp") for f in (tmp_path / "reg" / "artifacts").iterdir())
    reg = Registry(tmp_path / "reg")
    assert reg.artifact_path(reg.add_artifact(src)).read_bytes() == src.read_bytes()


def test_t8_a_stored_copy_that_does_not_match_is_replaced(tmp_path):
    src = tmp_path / "a.bin"
    src.write_bytes(b"x" * 1000)
    reg = Registry(tmp_path / "reg")
    d = reg.add_artifact(src)
    (tmp_path / "reg" / "artifacts" / d.replace(":", "_")).write_bytes(b"x" * 10)  # as older versions left it
    with pytest.raises(FileNotFoundError, match="altered"):
        reg.artifact_path(d)
    assert reg.add_artifact(src) == d
    assert reg.artifact_path(d).read_bytes() == src.read_bytes()


def test_t8_a_copy_that_does_not_match_its_digest_is_refused_and_removed(tmp_path, monkeypatch):
    src = tmp_path / "a.bin"
    src.write_bytes(b"x" * 1000)
    reg = Registry(tmp_path / "reg")
    monkeypatch.setattr("shutil.copyfile", lambda s, d: Path(d).write_bytes(b"other"))
    with pytest.raises(OSError, match="does not match"):
        reg.add_artifact(src)
    assert list((tmp_path / "reg" / "artifacts").iterdir()) == []


# ------------------------------------------------------------------ T9


class Alias:
    """One alias and three registered candidates. `verify_promotion` has its own tests."""

    def __init__(self, tmp_path):
        self.reg = Registry(tmp_path / "reg")
        self.dep = Deployments(self.reg)
        self.cands = {n: lora_retrieval(self.reg, tmp_path, adapter=n.encode()) for n in "ABC"}
        self.ids = {n: self.reg.add_candidate(c) for n, c in self.cands.items()}
        self.n = 0

    def promote(self, name):
        self.n += 1
        v = VerifiedPromotion(
            alias="x",
            candidate_id=self.ids[name],
            candidate_digest=self.cands[name].digest,
            decision_digest="sha256:" + "de" * 32,
            policy_digest="sha256:" + "70" * 32,
            approver="owner",
            reason="r",
            request_digest=f"sha256:{self.n:064x}",
            evidence_binding_digest=None,
            checks=(),
            _token=promotion._TOKEN,
        )
        return self.dep.promote("x", v)

    def rollback(self):
        return self.dep.rollback("x", "owner", "r")

    def do(self, steps):
        """Letters promote, "<" rolls back; returns what is deployed after each step."""
        names = {v: k for k, v in self.ids.items()} | {None: "-"}
        out = ""
        for s in steps:
            self.rollback() if s == "<" else self.promote(s)
            out += names[self.dep.current("x")]
        return out


@pytest.mark.parametrize(
    "steps, deployed",
    [
        ("AB<C<", "ABACA"),  # the candidate to return to was itself reached by a rollback
        ("ABC<<<", "ABCBA-"),  # all the way back: before the first promotion nothing was deployed
        ("AB<C<<B", "ABACA-B"),  # and an alias that is empty again can be used again
        ("ABC<<C<<", "ABCBACA-"),
        ("AA<<", "AAA-"),
        ("ABA<<", "ABABA"),
    ],
)
def test_t9_rollback_undoes_the_promotions_one_by_one(tmp_path, steps, deployed):
    assert Alias(tmp_path).do(steps) == deployed


@pytest.mark.parametrize("steps", ["", "A<", "ABC<<<"])
def test_t9_rollback_with_nothing_deployed_is_refused_and_changes_nothing(tmp_path, steps):
    a = Alias(tmp_path)
    a.do(steps)
    before = a.dep.history("x")
    with pytest.raises(LookupError, match="no deployment"):
        a.rollback()
    assert a.dep.history("x") == before and a.dep.current("x") is None


def test_t9_rows_say_what_is_deployed_and_what_comes_before(tmp_path):
    a = Alias(tmp_path)
    a.do("ABC")
    row = a.rollback()
    assert (row["candidate"], row["from"], row["previous"]) == (a.ids["B"], a.ids["C"], a.ids["A"])
    assert row["candidate_digest"] == a.cands["B"].digest


def test_t9_a_log_written_before_the_repair_can_be_rolled_back(tmp_path):
    a = Alias(tmp_path)
    a.do("AB<")
    rows = [json.loads(x) for x in a.dep.log.read_text().splitlines()]
    del rows[-1]["candidate_digest"]  # rollback rows had none
    a.dep.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert a.do("C<<") == "CA-"


def test_t9_a_changed_identity_is_still_refused(tmp_path):
    a = Alias(tmp_path)
    a.do("AB<C")
    rows = [json.loads(x) for x in a.dep.log.read_text().splitlines()]
    rows[0]["candidate_digest"] = "sha256:" + "00" * 32
    a.dep.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(OSError, match="identity changed"):
        a.rollback()
    assert a.dep.current("x") == a.ids["C"]


def test_t9_a_log_that_contradicts_itself_is_refused(tmp_path):
    a = Alias(tmp_path)
    a.do("ABC<")
    rows = [json.loads(x) for x in a.dep.log.read_text().splitlines()]
    rows[-1]["candidate"] = a.ids["A"]  # C rolled back to A, although B came before it
    a.dep.log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="does not follow"):
        a.rollback()

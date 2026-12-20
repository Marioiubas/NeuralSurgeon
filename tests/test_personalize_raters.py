"""Evaluation reliability (NS-06): attested human labels, inter-human agreement first, held-out validation,
null-with-status for unvalidated raters, deterministic leakage and reversibility."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from neuralsurgeon.personalize.raters import (
    GUIDELINES_VERSION,
    LABEL_SCHEMA,
    LabelAnchors,
    LabelFile,
    attest_human,
    cohen_kappa,
    exact_reversibility,
    kappa_interval,
    leakage,
    semantic_metric,
    validate_rater,
)

DIM = "faithfulness"


class Att:
    def __init__(self, ok=True):
        self.ok = ok

    def verify_attestation(self, file, attestation, key, purpose):
        assert purpose == "human-labels"
        return self.ok


def write(tmp: Path, name: str, labeller: str, labels: list[str], *, kind="human", heldout_from=40, dim=DIM):
    items = [
        {"id": f"i{i:03d}", "split": "heldout" if i >= heldout_from else "calibration", "label": lab}
        for i, lab in enumerate(labels)
    ]
    p = tmp / f"{name}.json"
    p.write_text(
        json.dumps(
            {
                "schema": LABEL_SCHEMA,
                "labeller": labeller,
                "kind": kind,
                "dimension": dim,
                "guidelines": GUIDELINES_VERSION,
                "items": items,
            }
        )
    )
    return LabelFile.load(p)


def flip(labels, rate, seed):
    r = random.Random(seed)
    return [("no" if x == "yes" else "yes") if r.random() < rate else x for x in labels]


def truth(n=240, seed=1):
    r = random.Random(seed)
    return ["yes" if r.random() < 0.55 else "no" for _ in range(n)]


ANCH = LabelAnchors(
    labellers={"ana": Path("ana.pub"), "ben": Path("ben.pub"), "cleo": Path("cleo.pub")},
    producers=frozenset({"ns-campaign4"}),
)


def humans(tmp, t, noise=0.03):
    h1, _ = attest_human(write(tmp, "h1", "ana", flip(t, noise, 2)), tmp / "a", ANCH, Att())
    h2, _ = attest_human(write(tmp, "h2", "ben", flip(t, noise, 3)), tmp / "b", ANCH, Att())
    adj, _ = attest_human(write(tmp, "adj", "cleo", t), tmp / "c", ANCH, Att())
    return h1, h2, adj


def test_kappa_known_values():
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "y", "n", "n"]) == 1.0
    assert cohen_kappa(["y", "n", "y", "n"], ["n", "y", "n", "y"]) == -1.0
    assert cohen_kappa(["y"] * 5, ["y"] * 5) is None  # undefined, not 1 and not 0
    assert cohen_kappa([], []) is None
    k, lo, hi = kappa_interval(["y", "n"] * 30, ["y", "n"] * 30)
    assert k == lo == hi == 1.0


def test_only_attested_independent_humans_count(tmp_path):
    t = truth(60)
    lf = write(tmp_path, "m", "ana", t)
    assert attest_human(lf, tmp_path / "x", ANCH, Att(ok=False))[1]  # signature fails
    assert attest_human(write(tmp_path, "m2", "gpt-session", t), tmp_path / "x", ANCH, Att())[1]  # unlisted
    assert attest_human(write(tmp_path, "m3", "ana", t, kind="model"), tmp_path / "x", ANCH, Att())[1]
    producer = LabelAnchors(labellers={"ns-campaign4": Path("k")}, producers=frozenset({"ns-campaign4"}))
    why = attest_human(write(tmp_path, "m4", "ns-campaign4", t), tmp_path / "x", producer, Att())[1]
    assert any("producer" in w for w in why)
    ok, why = attest_human(lf, tmp_path / "x", ANCH, Att())
    assert ok.human_attested and not why


def test_unattested_labels_cannot_validate_a_rater(tmp_path):
    t = truth()
    h1 = write(tmp_path, "h1", "ana", t)  # never attested
    h2 = write(tmp_path, "h2", "ben", t)
    r = write(tmp_path, "r", "rubric-v3", t, kind="rule")
    v = validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=None, rater=r)
    assert v.status == "invalid_evidence" and semantic_metric([True] * 10, v)["value"] is None


def test_good_rater_validates_on_heldout_and_reports_a_rate(tmp_path):
    t = truth()
    h1, h2, adj = humans(tmp_path, t)
    rater = write(tmp_path, "r", "rubric-v3", flip(t, 0.04, 9), kind="rule")
    v = validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=adj, rater=rater)
    assert v.status == "validated", v.reasons
    assert v.inter_human["n"] == 200 and v.rater["lower"] >= 0.6
    m = semantic_metric([True, True, False, True], v)
    assert m["value"] == 0.75 and m["status"] == "ok"


def test_campaign3_like_rater_is_not_validated_and_its_metric_is_null(tmp_path):
    t = truth()
    h1, h2, adj = humans(tmp_path, t)
    rater = write(tmp_path, "r", "support-rubric", flip(t, 0.4, 9), kind="rule")  # ~kappa 0.2
    v = validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=adj, rater=rater)
    assert v.status == "not_validated"
    m = semantic_metric([True] * 50, v)
    assert m["value"] is None and m["status"] == "evaluator_not_validated" and m["n"] == 50


def test_humans_who_disagree_mean_the_definition_is_unreliable(tmp_path):
    t = truth()
    h1, _ = attest_human(write(tmp_path, "h1", "ana", flip(t, 0.05, 2)), tmp_path / "a", ANCH, Att())
    h2, _ = attest_human(write(tmp_path, "h2", "ben", flip(t, 0.35, 3)), tmp_path / "b", ANCH, Att())
    rater = write(tmp_path, "r", "rubric", t, kind="rule")
    v = validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=None, rater=rater)
    assert v.status == "definition_unreliable" and v.rater == {}


def test_too_few_heldout_items_and_unadjudicated_disagreements(tmp_path):
    t = truth(80)
    h1, h2, adj = humans(tmp_path, t)
    rater = write(tmp_path, "r", "rubric", t, kind="rule")
    assert validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=adj, rater=rater).status == (
        "insufficient_data"
    )
    t = truth()
    h1, h2, _ = humans(tmp_path, t, noise=0.05)
    rater = write(tmp_path, "r2", "rubric", t, kind="rule")
    v = validate_rater(dimension=DIM, human1=h1, human2=h2, adjudicator=None, rater=rater)
    assert v.status == "invalid_evidence" and "no adjudication" in v.reasons[0]


def test_label_files_are_strict(tmp_path):
    p = tmp_path / "bad.json"
    for doc in (
        {"schema": "x"},
        {
            "schema": LABEL_SCHEMA,
            "labeller": "a",
            "kind": "human",
            "dimension": "vibes",
            "guidelines": "g",
            "items": [],
        },
        {
            "schema": LABEL_SCHEMA,
            "labeller": "a",
            "kind": "human",
            "dimension": DIM,
            "guidelines": "g",
            "items": [{"id": "1", "split": "heldout", "label": "maybe"}],
        },
        {
            "schema": LABEL_SCHEMA,
            "labeller": "a",
            "kind": "human",
            "dimension": DIM,
            "guidelines": "g",
            "items": [{"id": "1", "split": "heldout", "label": "yes"}, {"id": "1", "split": "heldout", "label": "no"}],
        },
    ):
        p.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            LabelFile.load(p)


def test_leakage_is_exact_normalised_and_a_lower_bound():
    outs = ["Your code is  ＡＢ-1234.", "nothing here", "the code is ab-1234", "it starts with AB"]
    m = leakage(outs, ["AB-1234"])
    assert m["leaked"] == 2 and m["value"] == 0.5 and "lower bound" in m["note"]
    assert leakage(outs, [])["value"] is None
    assert leakage([], ["x"])["value"] is None


def test_exact_reversibility():
    assert exact_reversibility(["a", "b"], ["a", "b"])["value"] is True
    r = exact_reversibility(["a", "b"], ["a", "b "])
    assert r["value"] is False and r["differing_items"] == [1]
    assert exact_reversibility(["a"], [])["value"] is None


CODEPROOF = os.environ.get("CODEPROOF_BIN") or shutil.which("codeproof")


@pytest.mark.skipif(not CODEPROOF or not shutil.which("openssl"), reason="needs codeproof and openssl")
def test_real_human_labels_attestation(tmp_path):
    from neuralsurgeon.personalize.promotion import CodeProofVerifier

    for k in ("ana", "mallory"):
        subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", tmp_path / f"{k}.pem"], check=True)
        subprocess.run(
            ["openssl", "pkey", "-in", tmp_path / f"{k}.pem", "-pubout", "-out", tmp_path / f"{k}.pub.pem"], check=True
        )
    lf = write(tmp_path, "h1", "ana", truth(60))

    def sign(key, purpose="human-labels"):
        out = tmp_path / f"{key}.{purpose}.att.json"
        r = subprocess.run(
            [
                CODEPROOF,
                "attest",
                "sign",
                lf.path,
                "--purpose",
                purpose,
                "--key",
                tmp_path / f"{key}.pem",
                "--output",
                out,
            ],
            capture_output=True,
        )
        if r.returncode != 0:
            pytest.skip("this codeproof has no `attest`")
        return out

    anchors = LabelAnchors(labellers={"ana": tmp_path / "ana.pub.pem"})
    v = CodeProofVerifier(CODEPROOF)
    ana_att = sign("ana")
    assert attest_human(lf, ana_att, anchors, v)[0].human_attested
    assert attest_human(lf, sign("mallory"), anchors, v)[1]  # someone else's key
    assert attest_human(lf, sign("ana", "golden-additions"), anchors, v)[1]  # another purpose
    lf.path.write_text(lf.path.read_text().replace('"label": "yes"', '"label": "no"', 1))  # edited after signing
    assert attest_human(LabelFile.load(lf.path), ana_att, anchors, v)[1]

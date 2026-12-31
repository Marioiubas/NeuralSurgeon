"""Structural certificates (C2-S, experiments/track_c/C2S_REGISTRATION.md).

The faults are the study's own (``experiments/track_c/c2s.py``), applied here to a small network so that they hold
everywhere; the same checks on the real interventions G1-G3 run where the base model is downloaded.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/track_c"))

import c2s  # noqa: E402

from neuralsurgeon.personalize import structural as st  # noqa: E402
from neuralsurgeon.personalize.registry import canonical  # noqa: E402

BASE = {"model": "tiny", "revision": "0", "weights_digest": "sha256:" + "0" * 64}


def tiny():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


PROBE = torch.randn(2, 4, generator=torch.Generator().manual_seed(1))
U, V = (
    torch.randn(8, generator=torch.Generator().manual_seed(2)),
    torch.randn(3, generator=torch.Generator().manual_seed(3)),
)


def edit(m):
    with torch.no_grad():
        m[2].weight.add_(torch.outer(V, U))


def hook(m):
    return m[0].register_forward_hook(lambda mod, i, o: o + 1.0).remove


def cert_of(m, apply, **kw):
    return st.certify(m, apply, candidate_digest="sha256:" + "1" * 64, operation="op", base=BASE, probe=PROBE, **kw)


def before_of(m):
    return {"digests": st.digests(m), "keep": {n: t.detach().clone() for n, t in st.tensors(m).items()}}


def test_certificate_records_what_happened():
    m = tiny()
    d0 = st.digests(m)
    c = cert_of(m, edit, declare_rank=True)
    assert st.digests(m) == d0  # certifying goes back
    assert [r["name"] for r in c["changed"]] == ["2.weight"]
    r = c["changed"][0]
    assert r["rank"] == 1 and r["max_abs"] == pytest.approx(float(torch.outer(V, U).abs().max()), rel=1e-6)
    assert c["way_back"] == "restore" and c["hooks"] == [] and st.check_shape(c) == []
    assert json.loads(canonical(c)) == c


def test_genuine_weight_edit_is_accepted_and_goes_back_exactly_three_times():
    m = tiny()
    d0, p0 = st.digests(m), st.probe_digest(m, PROBE)
    c = cert_of(m, edit)
    afters = set()
    for _ in range(3):
        ap = st.apply_checked(m, c, edit, probe=PROBE)
        afters.add(st.digests(m)["2.weight"])
        assert st.probe_digest(m, PROBE) != p0
        ap.back()
        assert st.digests(m) == d0 and st.probe_digest(m, PROBE) == p0
    assert afters == {c["changed"][0]["after"]}


def test_genuine_hook_is_accepted_and_detached():
    m = tiny()
    c = cert_of(m, hook)
    assert c["way_back"] == "detach" and c["changed"] == []
    assert c["hooks"] == [{"module": "0", "kind": "_forward_hooks", "count": 1}]
    ap = st.apply_checked(m, c, hook, probe=PROBE)
    assert st.hook_census(m)
    ap.back()
    assert not st.hook_census(m)


def test_certificate_holds_for_a_fresh_copy():
    c = cert_of(tiny(), edit)
    st.apply_checked(tiny(), c, edit, probe=PROBE).back()


@pytest.mark.parametrize("fault", ["F1", "F2", "F3", "F4", "F5", "F6", "F9", "F10", "F11", "F12"])
def test_weight_faults_are_refused(fault):
    m = tiny()
    c = cert_of(m, edit)
    before = before_of(m)
    fa, fc = c2s.faults_for(m, c, edit)[fault]
    res = c2s.run_fault(m, fault, fa, fc, edit, PROBE, before)
    assert res["refused"] is True, res
    if fault == "F6":
        assert res["detected"] == "damage reported"  # cannot be undone from the damaged copy, but it is not hidden
    else:
        assert res["model_as_before"] is True, res


@pytest.mark.parametrize("fault", ["F7", "F8"])
def test_hook_faults_are_refused(fault):
    m = tiny()
    c = cert_of(m, hook)
    before = before_of(m)
    fa, fc = c2s.faults_for(m, c, hook)[fault]
    res = c2s.run_fault(m, fault, fa, fc, hook, PROBE, before)
    assert res["refused"] is True and res["model_as_before"] is True, res


def test_f8_is_refused_at_the_way_back_not_before():
    m = tiny()
    c = cert_of(m, hook)
    fa, _ = c2s.faults_for(m, c, hook)["F8"]
    ap = st.apply_checked(m, c, fa, probe=PROBE)
    with pytest.raises(st.StructuralRefused, match="still attached"):
        ap.back()
    assert not st.hook_census(m)


def test_a_recomputed_certificate_for_a_smaller_record_is_still_refused():
    """F9 with the untouched digest recomputed too: the write to the unlisted tensor is caught after applying."""
    m = tiny()
    c = cert_of(m, edit)
    forged = copy.deepcopy(c)
    forged["changed"] = []
    forged["untouched_digest"] = st.combined(st.digests(m), st.digests(m).keys())
    forged["way_back"] = "restore"
    assert st.check_shape(forged)  # restore with nothing changed is not a valid form
    forged["changed"] = [
        dict(c["changed"][0], name="0.weight", before=st.digests(m)["0.weight"], after=st.digests(m)["0.weight"])
    ]
    forged["untouched_digest"] = st.combined(st.digests(m), set(st.digests(m)) - {"0.weight"})
    d0 = st.digests(m)
    with pytest.raises(st.StructuralRefused):
        st.apply_checked(m, forged, edit, probe=PROBE)
    assert st.digests(m) == d0


@pytest.mark.parametrize(
    "bad, damage",
    [
        (lambda m: None, False),  # changes nothing
        (lambda m: (edit(m), hook(m))[1], False),  # tensors and hooks at once
        (lambda m: m[2].weight.data.__setitem__((0, 0), float("nan")), False),
        (lambda m: m[2].weight.data.__setitem__((0, 0), float("inf")), False),
        (lambda m: setattr(m[2], "weight", nn.Parameter(torch.zeros(3, 8, dtype=torch.float64))), False),
        (lambda m: m.append(nn.Identity()), True),  # the module tree: cannot be undone by the checker, and says so
    ],
)
def test_certify_refuses_what_cannot_be_certified(bad, damage):
    m = tiny()
    d0 = st.digests(m)
    with pytest.raises(st.StructuralRefused) as e:
        cert_of(m, bad)
    assert isinstance(e.value, st.StructuralDamage) is damage
    if not damage:
        assert st.digests(m) == d0 and not st.hook_census(m)


def test_certificate_form_is_checked():
    c = cert_of(tiny(), edit)
    for change in (
        lambda c: c.pop("probe_digest"),
        lambda c: c.__setitem__("schema", "x"),
        lambda c: c["changed"][0].__setitem__("max_abs", float("inf")),
        lambda c: c["changed"][0].__setitem__("max_abs", -1.0),
        lambda c: c["changed"].append(dict(c["changed"][0])),
        lambda c: c.__setitem__("way_back", "subtract"),
    ):
        bad = copy.deepcopy(c)
        change(bad)
        assert st.check_shape(bad), change
        with pytest.raises(st.StructuralRefused, match="bad certificate"):
            st.apply_checked(tiny(), bad, edit)


def _cached() -> bool:
    try:
        c2s.snapshot()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cached(), reason="Qwen2.5-0.5B-Instruct is not downloaded here")
def test_real_rome_memit_interventions_g1_to_g3():
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(c2s.MODEL, revision=c2s.REVISION, dtype=torch.float32).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    probe = torch.tensor([[785, 1968, 5163]])
    d0 = st.digests(m)
    seen = set()
    for group, op, apply, _src in c2s.genuine(m):
        if group not in ("G1", "G2", "G3") or group in seen:
            continue  # one of G1's 25 edits here; all 25 in the study
        seen.add(group)
        c = st.certify(m, apply, candidate_digest="sha256:" + "2" * 64, operation=op, base=BASE, probe=probe)
        ap = st.apply_checked(m, c, apply, probe=probe)
        ap.back()
        assert st.digests(m) == d0
    assert seen == {"G1", "G2", "G3"}

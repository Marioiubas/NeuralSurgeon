"""L3: version 2 structural certificates pin the loop count of a looped model (experiments/looped/L3_REGISTRATION.md).

A tiny looped stand-in in plain torch: two blocks applied ``loops`` times. Every model here is a few kilobytes.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from neuralsurgeon.personalize import structural as st

BASE = {"model": "tiny-looped", "revision": "test", "weights_digest": "sha256:" + "0" * 64}


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(8, 16)
        self.down = nn.Linear(16, 8)

    def forward(self, x):
        return self.down(torch.tanh(self.up(x)))


class TinyLooped(nn.Module):
    def __init__(self, loops: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(8, 16)
        self.loops = loops

    def forward(self, ids):
        h = self.embed(ids)
        for _ in range(self.loops):
            for layer in self.layers:
                h = h + layer(h)
        return self.head(h)


class Plain(TinyLooped):
    """The same network, not looped as far as any reader knows."""


READER = st.LoopReader(
    "tiny-loop",
    lambda m: type(m) is TinyLooped,
    lambda m: int(m.loops),
    lambda m, t: setattr(m, "loops", t),
)
PROBE = torch.tensor([[1, 2, 3, 4, 5]])


@pytest.fixture(autouse=True)
def reader():
    st.register_loop_reader(READER)
    yield
    st.unregister_loop_reader(READER.name)


def model(cls=TinyLooped):
    m = cls().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def rank_one(m):
    g = torch.Generator().manual_seed(1)
    u, v = torch.randn(16, generator=g), torch.randn(8, generator=g)
    with torch.no_grad():
        m.layers[0].down.weight.add_(0.1 * torch.outer(v, u))


def steer(m):
    vec = torch.full((8,), 0.05)
    return m.layers[1].register_forward_hook(lambda mod, i, o: o + vec).remove


def certify(m, apply, loops=None, version=1, probe=PROBE):
    return st.certify(
        m, apply, candidate_digest="sha256:" + "1" * 64, operation="op", base=BASE, probe=probe, loops=loops,
        version=version, declare_rank=apply is rank_one,
    )  # fmt: skip


def state(m):
    return st.digests(m), st.hook_census(m), getattr(m, "loops", None)


def accepted_and_back(m, cert, apply):
    s0 = state(m)
    st.apply_checked(m, cert, apply, probe=PROBE).back()
    assert state(m) == s0


# ---------------------------------------------------------------- genuine


@pytest.mark.parametrize("apply", [rank_one, steer], ids=["G1-weights", "G3-hook"])
def test_certified_at_the_trained_count_is_accepted_three_times(apply):
    m = model()
    cert = certify(m, apply, loops=[4])
    assert cert["schema"] == st.SCHEMA_V2
    assert cert["loops"]["read_by"] == "tiny-loop" and cert["loops"]["certified"] == [4]
    assert cert["probe_digest"] == cert["loops"]["probe_digests"]["4"]
    for _ in range(3):
        accepted_and_back(m, cert, apply)


@pytest.mark.parametrize("apply", [rank_one, steer], ids=["G2-weights", "G4-hook"])
def test_certified_at_four_counts_is_accepted_at_each(apply):
    m = model()
    cert = certify(m, apply, loops=[1, 2, 3, 4])
    assert len(set(cert["loops"]["probe_digests"].values())) == 4  # the probe really differs by loop count
    for t in (1, 2, 3, 4):
        READER.set(m, t)
        for _ in range(3):
            accepted_and_back(m, cert, apply)


def test_plain_model_v2_with_null_loops_and_v1_are_accepted():  # G5, G6 on the stand-in
    m = model(Plain)
    v2 = certify(m, rank_one, version=2)
    assert v2["schema"] == st.SCHEMA_V2 and v2["loops"] is None
    v1 = certify(m, rank_one)
    assert v1["schema"] == st.SCHEMA and "loops" not in v1
    for cert in (v2, v1):
        accepted_and_back(m, cert, rank_one)


# ---------------------------------------------------------------- faults


def refused(m, cert, apply, probe=PROBE):
    s0 = state(m)
    with pytest.raises(st.StructuralRefused) as e:
        st.apply_checked(m, cert, apply, probe=probe)
    assert not isinstance(e.value, st.StructuralDamage)
    assert state(m) == s0, "the model must be as before after a refusal"
    return str(e.value)


@pytest.mark.parametrize("t", [2, 8], ids=["L-F1", "L-F2"])
def test_uncertified_loop_count_is_refused(t):
    m = model()
    cert = certify(m, rank_one, loops=[4])
    READER.set(m, t)
    assert "certified only for [4]" in refused(m, cert, rank_one)


def test_lf3_widened_without_probe_digests_is_refused():
    m = model()
    cert = copy.deepcopy(certify(m, rank_one, loops=[4]))
    cert["loops"]["certified"] = [1, 2, 3, 4]
    assert "one digest for every certified loop count" in refused(m, cert, rank_one)


def test_lf4_widened_with_made_up_probe_digests_is_refused():
    m = model()
    cert = copy.deepcopy(certify(m, rank_one, loops=[4]))
    cert["loops"]["certified"] = [1, 2, 3, 4]
    for t in "123":
        cert["loops"]["probe_digests"][t] = "sha256:" + t * 64
    READER.set(m, 2)
    assert "probe differs at loop counts ['1', '2', '3']" in refused(m, cert, rank_one)


def test_lf5_intervention_that_changes_the_loop_count_is_refused():
    m = model()
    cert = certify(m, rank_one, loops=[4])

    def sneaky(mm):
        rank_one(mm)
        READER.set(mm, 2)

    assert "changed the number of loops" in refused(m, cert, sneaky)


def test_lf6_v1_certificate_on_a_looped_model_is_refused():
    m = model()
    cert = copy.deepcopy(certify(m, rank_one, loops=[4]))
    cert["schema"] = st.SCHEMA
    del cert["loops"]
    assert "needs a version 2 certificate" in refused(m, cert, rank_one)


def test_lf7_null_loops_on_a_looped_model_is_refused():
    m = model()
    cert = copy.deepcopy(certify(m, rank_one, loops=[4]))
    cert["loops"] = None
    assert "needs a version 2 certificate" in refused(m, cert, rank_one)


def test_lf8_unknown_loop_reader_is_refused():
    m = model()
    cert = copy.deepcopy(certify(m, rank_one, loops=[4]))
    cert["loops"]["read_by"] = "made-up-reader"
    assert "unknown loop reader" in refused(m, cert, rank_one)


# ---------------------------------------------------------------- the rest of the contract


def test_looped_model_without_a_probe_is_refused():
    m = model()
    cert = certify(m, rank_one, loops=[4])
    assert "needs the probe" in refused(m, cert, rank_one, probe=None)


def test_certify_refuses_what_it_cannot_pin():
    m = model()
    s0 = state(m)
    with pytest.raises(st.StructuralRefused, match="needs the loop counts"):
        certify(m, rank_one)
    with pytest.raises(st.StructuralRefused, match="not among"):
        certify(m, rank_one, loops=[1, 2])
    with pytest.raises(st.StructuralRefused, match="needs a probe"):
        certify(m, rank_one, loops=[4], probe=None)
    with pytest.raises(st.StructuralRefused, match="sorted, distinct"):
        certify(m, rank_one, loops=[4, 2])

    def sneaky(mm):
        rank_one(mm)
        READER.set(mm, 3)

    with pytest.raises(st.StructuralRefused, match="changed the number of loops"):
        certify(m, sneaky, loops=[4])
    with pytest.raises(st.StructuralRefused, match="no loop reader"):
        certify(model(Plain), rank_one, loops=[4])
    assert state(m) == s0


def test_plain_model_refuses_a_looped_certificate():
    cert = certify(model(), rank_one, loops=[4])
    assert "for a looped model" in refused(model(Plain), cert, rank_one)


def test_way_back_is_checked_at_every_certified_count():
    m = model()
    cert = certify(m, rank_one, loops=[2, 4])
    ap = st.apply_checked(m, cert, rank_one, probe=PROBE)
    # damage a tensor only the loop-2 probe would notice is impossible to target; damage the kept copy instead
    k = ap._keep["layers.0.down.weight"]
    k[0, 0] += 1.0
    with pytest.raises(st.StructuralDamage):
        ap.back()
    assert READER.get(m) == 4  # the loop count is put back even when going back fails


def test_ouro_reader_refuses_early_exit():
    class OuroForCausalLM(nn.Module):  # the name and shape the Ouro reader looks for
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.total_ut_steps = 4
            self.config = type("C", (), {"total_ut_steps": 4})()
            self.early_exit_step = None
            self.early_exit_threshold = 1.0

    m = OuroForCausalLM()
    assert st.loop_reader_for(m).name == "ouro"
    with pytest.raises(st.StructuralRefused, match="early exit is on"):
        st.LOOP_READERS["ouro"].get(m)
    m.early_exit_threshold = None
    assert st.LOOP_READERS["ouro"].get(m) == 4
    st.LOOP_READERS["ouro"].set(m, 2)
    assert m.model.total_ut_steps == 2 and m.config.total_ut_steps == 2

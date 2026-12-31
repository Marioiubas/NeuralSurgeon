"""L1: the registered H1-H3 rules, and the harness on a tiny random Ouro (no download, a few MB)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization"):
    sys.path.insert(0, str(p))

import l1_analysis as A  # noqa: E402

COUNTS = [1, 2, 3, 4, 6, 8]


def fact(arms: dict[str, dict[int, tuple[bool, list[bool]]]], side: dict | None = None) -> dict:
    out = {"arms": {}}
    for arm, by in arms.items():
        out["arms"][arm] = {}
        for c, (e, p) in by.items():
            out["arms"][arm][str(c)] = {"efficacy": e, "paraphrase": p}
            if side and arm != "C":
                out["arms"][arm][str(c)]["side"] = side
    return out


def log(facts, usable=(2, 3, 4, 6, 8)) -> dict:
    return {
        "status": "done",
        "settings": {"counts": COUNTS},
        "reference": {str(c): {"usable": c in usable} for c in COUNTS},
        "facts": facts,
    }


GOOD_SIDE = {"neighbourhood": 1.0, "world": 1.0, "ppl_change": 0.0}


def uniform(e_by_count: dict[int, float], n: int = 20) -> list[tuple[bool, list[bool]]]:
    """n facts; at count c the first round(e*n) facts give the target (efficacy and all three paraphrases)."""
    rows = []
    for i in range(n):
        rows.append({c: (i < round(e * n), [i < round(e * n)] * 3) for c, e in e_by_count.items()})
    return rows


def build(r: dict[int, float], rm: dict[int, float], c: dict[int, float], usable=(2, 3, 4, 6, 8)) -> dict:
    R, RM, C = uniform(r), uniform(rm), uniform(c)
    return log([fact({"R": R[i], "R-mean": RM[i], "C": C[i]}, GOOD_SIDE if i < 8 else None) for i in range(20)], usable)


ALL = dict.fromkeys(COUNTS, 1.0)


def test_holds_when_every_usable_count_is_within_point_two():
    out = A.analyse(build(ALL | {2: 0.8, 8: 0.85}, ALL, ALL))
    assert out["H2"]["R"]["verdict"] == "holds"
    assert out["H1"]["holds"] is True
    assert out["H3"]["R"]["verdict"] == "no loss above 0.2"


def test_breaks_at_a_loss_of_point_four_and_unusable_counts_are_not_judged():
    out = A.analyse(build(ALL | {1: 0.0, 6: 0.6}, ALL | {1: 0.0}, ALL, usable=(2, 3, 4, 6, 8)))
    assert out["H2"]["R"]["verdict"] == "breaks"
    assert out["H2"]["R-mean"]["verdict"] == "holds"  # count 1 is not usable, so its 0.0 is not judged
    assert "1" in out["unusable_counts"]


def test_partial_between_the_two_thresholds():
    assert A.analyse(build(ALL | {6: 0.7}, ALL, ALL))["H2"]["R"]["verdict"] == "partial"


def test_not_testable_when_the_edit_does_not_take():
    out = A.analyse(build(dict.fromkeys(COUNTS, 0.45), ALL, ALL))
    assert out["H2"]["R"]["verdict"] == "not testable"
    assert out["H1"]["bars"]["efficacy>=0.9"] is False and out["H1"]["holds"] is False


def test_h3_edit_specific_versus_model_property():
    edit = A.analyse(build(ALL | {8: 0.5}, ALL | {8: 0.5}, ALL))
    assert edit["H3"]["R"]["verdict"] == "edit-specific"
    model = A.analyse(build(ALL | {8: 0.5}, ALL, ALL | {8: 0.5}))
    assert model["H3"]["R"]["verdict"] == "property of the model at that depth"


def test_void_and_wilson():
    assert A.analyse({"status": "void: 9 unknown test facts, fewer than 12"})["verdict"] == "void"
    lo, hi = A.wilson(16, 20)
    assert 0.57 < lo < 0.59 and 0.91 < hi < 0.93


def test_data_is_campaign_three_ws4s():
    import l1

    d = l1.l1_data()
    assert [len(d[k]) for k in ("calibration", "test", "neighbours", "world", "prefixes")] == [8, 50, 22, 40, 10]
    for f in d["test"][:20]:  # the statement arm C puts before each prompt
        assert f["statement"] == f"{f['edit']} {f['target']}."


# ---------------------------------------------------------------- the harness on a tiny random Ouro

transformers = pytest.importorskip("transformers")
needs_455 = pytest.mark.skipif(
    transformers.__version__ != "4.57.6", reason="the vendored Ouro code needs transformers 4.57.6"
)


@pytest.fixture
def tiny_run(monkeypatch):
    import l1
    import ouro
    import torch
    import weight_edit as we
    from ouro.configuration_ouro import OuroConfig
    from ouro.modeling_ouro import OuroForCausalLM

    from neuralsurgeon.store import tensor_digest

    try:
        folder = ouro.snapshot()
    except Exception:
        pytest.skip("the Ouro snapshot (for its tokenizer) is not downloaded here")
    monkeypatch.setattr(l1, "COUNTS", [1, 4])
    monkeypatch.setattr(l1, "LAYER_GRID", [0, 1])
    monkeypatch.setattr(l1, "PPL_TOKENS", 64)
    monkeypatch.setattr(we, "COV_TOKENS", 256)
    monkeypatch.setattr(we, "STEPS", 3)
    torch.manual_seed(0)
    cfg = OuroConfig(
        vocab_size=49152, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=512, total_ut_steps=4, use_cache=True, pad_token_id=0,
    )  # fmt: skip
    m = OuroForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    ouro.set_loops(m, 4)
    tok = transformers.AutoTokenizer.from_pretrained(folder)
    tok.pad_token = tok.eos_token
    r = object.__new__(l1.Run)
    data = l1.l1_data()
    data["neighbours"], data["world"] = data["neighbours"][:3], data["world"][:4]
    r.model, r.tok, r.data, r.seconds = m, tok, data, {}
    r.base = {li: tensor_digest(we.mlp_out(m, li).weight) for li in l1.LAYER_GRID}
    r.prepare()
    return r, l1


@needs_455
def test_frozen_editor_uses_the_last_loop_key_and_r_mean_the_average(tiny_run):
    r, l1 = tiny_run
    f = r.data["test"][0]
    e = r.edit_once(0, f)
    rec = e["record"]
    assert rec["u_matches_last_loop_key"] == pytest.approx(1.0, abs=1e-3)
    assert sum(rec["u_mean_dot_key_per_loop"]) / 4 == pytest.approx(1.0, abs=1e-3)
    assert len(rec["key_cos_to_last_loop"]) == 4 and rec["key_cos_to_last_loop"][-1] == pytest.approx(1.0)


@needs_455
def test_arms_measure_every_count_and_leave_the_model_as_it_was(tiny_run):
    from neuralsurgeon.store import tensor_digest

    r, l1 = tiny_run
    f = r.data["test"][1]
    e = r.edit_once(1, f)
    out = r.arms(e, f, side=True)
    assert set(out) == {"R", "R-mean", "C"}
    for arm, by in out.items():
        assert set(by) == {"1", "4"}
        assert ("side" in by["4"]) == (arm != "C")
    assert r.model.model.total_ut_steps == 4
    assert {li: tensor_digest(l1.we.mlp_out(r.model, li).weight) for li in l1.LAYER_GRID} == r.base


@needs_455
def test_a_revert_that_does_not_restore_the_base_stops_the_run(tiny_run):
    r, l1 = tiny_run
    r.base[0] = "sha256:" + "0" * 64
    with pytest.raises(l1.HarnessFailure):
        r.revert()


@needs_455
def test_layer_choice_returns_a_layer_of_the_grid(tiny_run):
    r, l1 = tiny_run
    log: dict = {}
    assert r.choose_layer(log) in l1.LAYER_GRID
    assert set(log["layer_selection"]) == {"0", "1"}

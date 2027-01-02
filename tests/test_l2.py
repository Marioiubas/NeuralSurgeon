"""L2: the harness on a tiny random Ouro and a linear stand-in, and the analysis on hand-made inputs (section 6)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/looped"))

import l2_analysis as an  # noqa: E402

# ---------------------------------------------------------------- the analysis on hand-made inputs

LAYERS, LOOPS = 2, 4


def values(f, positions=2, layers=LAYERS):
    """A value per site key (component:layer:loop and component:layer:all), one per position."""
    out = {}
    for c in an.COMPONENTS:
        for li in range(layers):
            for t in [*range(1, LOOPS + 1), "all"]:
                out[f"{c}:{li}:{t}"] = [f(c, li, t, p) for p in range(positions)]
    return out


def fact(exact_f, atp_f, norm_f=None, subject="X", passed=True, T=3, positions=(1, 2), layers=LAYERS):
    """A fact whose AtP and norm are stored at every one of T positions, as the harness stores them."""
    full = {k: v for k, v in values(atp_f, T, layers).items() if not k.endswith(":all")}
    norm = {k: v for k, v in values(norm_f or (lambda *a: 0.0), T, layers).items() if not k.endswith(":all")}
    return {"subject": subject, "positions": list(positions), "exact": values(exact_f, len(positions), layers),
            "atp": full, "norm": norm, "check": {"passed": passed}}  # fmt: skip


def score(c, li, t, p):
    """A distinct value per site, larger for later layers and loops."""
    if t == "all":
        return 0.0
    return an.COMPONENTS.index(c) * 100 + li * 10 + t + p / 10


def shifted(f):
    """AtP stored at every position: the measured positions 1 and 2 carry f's values, position 0 is low."""
    return lambda c, li, t, p: f(c, li, t, p - 1) if p else -1e3


def edit(exact_found=True, subject="E"):
    """A planted edit at mlp, layer 1, subject position (measured index 0), among 8 layers: 32 layer-level sites."""

    def ex(c, li, t, p):
        if t == "all":
            return (5.0 if exact_found else -1.0) if (c, li, p) == ("mlp", 1, 0) else 0.01 * li
        return 0.0

    def at(c, li, t, p):  # per loop, stored positions 0-2: planted 1.0 per loop, a decoy 2.0 per loop
        return {("mlp", 1, 1): 1.0, ("attn", 1, 2): 2.0}.get((c, li, p), 0.0)

    return fact(ex, at, subject=subject, layers=8) | {"took": True}


def log(a_facts, b_edits, status="done"):
    return {"status": status, "loops": LOOPS, "edit_layer": 1, "A": {"facts": a_facts, "skipped": []},
            "B": {"edits": b_edits}}  # fmt: skip


def test_identical_rankings_overlap_fully_and_chance_is_k_squared_over_n():
    f = fact(score, shifted(score))
    m = an.fact_measures(f, LOOPS)
    n = 2 * LAYERS * LOOPS * 2  # attn and mlp, per loop, at 2 positions
    assert m["n_sites"] == n and m["primary_overlap"] == 10
    assert m["chance"] == pytest.approx(100 / n)
    assert m["spearman"] == pytest.approx(1.0)
    assert m["coverage"] == pytest.approx(1.0)  # AtP's top sites are at the later, measured positions


def test_ties_break_by_component_layer_loop_position():
    t = {(2, 0, 1, 0): 1.0, (1, 1, 1, 0): 1.0, (1, 0, 2, 1): 1.0, (1, 0, 2, 0): 1.0}
    assert an.top(t, 4) == [(1, 0, 2, 0), (1, 0, 2, 1), (1, 1, 1, 0), (2, 0, 1, 0)]


def test_resid_is_left_out_of_the_primary_measure():
    def ex(c, li, t, p):
        return 1000.0 if c == "resid" else score(c, li, t, p)

    m = an.fact_measures(fact(ex, score), LOOPS)
    assert m["primary_overlap"] == 10 and m["overlap_incl_resid"] < 10


def test_atp_is_read_at_the_measured_positions_only():
    # AtP's largest values sit at position 0, which is not measured; at the measured positions it agrees.
    def at(c, li, t, p):
        return 1e6 if p == 0 else score(c, li, t, p - 1)

    m = an.fact_measures(fact(score, at), LOOPS)
    assert m["primary_overlap"] == 10 and m["coverage"] == 0.0


def test_layer_level_atp_is_the_sum_over_loops():
    s = an.layer_sum({"mlp:0:1": [1.0], "mlp:0:2": [2.0], "mlp:0:3": [3.0], "mlp:0:4": [4.0]})
    assert s == {"mlp:0:all": [10.0]}


def test_planted_edit_found_at_the_layer_level_and_per_loop_ranks_reported():
    r = an.planted(edit(), 1, LOOPS)
    assert r["exact_found"] and r["exact_rank"] == 1
    assert r["atp_rank"] == 2 and r["atp_found"]
    assert set(r["per_loop"]) == {"1", "2", "3", "4"}


def test_h_loop_sign_test_needs_three_quarters():
    def with_errors(e1, e4):
        def at(c, li, t, p):
            return score(c, li, t, p - 1) + (e1 if t == 1 else e4 if t == LOOPS else 0.0) if p else 0.0

        return at

    facts = [fact(score, with_errors(0.5, 0.0), subject=f"F{i}") for i in range(15)]
    facts += [fact(score, with_errors(0.0, 0.5), subject=f"G{i}") for i in range(5)]
    out = an.analyse(log(facts, [edit(subject=f"E{i}") for i in range(6)]))
    assert out["H_loop"]["needed"] == 15 and out["H_loop"]["err1_gt_errlast"] == 15
    assert out["H_loop"]["verdict"] == "larger at the first loop"
    facts = facts[:14] + [fact(score, with_errors(0.0, 0.5), subject=f"H{i}") for i in range(6)]
    assert an.analyse(log(facts, [edit(subject=f"E{i}") for i in range(6)]))["H_loop"]["verdict"] == (
        "not loop-dependent by this test"
    )


def test_passed_not_passed_unreliable_and_norm_note():
    good = [fact(score, score, subject=f"F{i}") for i in range(16)]
    edits = [edit(subject=f"E{i}") for i in range(6)]
    out = an.analyse(log(good, edits))
    assert out["verdict"] == "passed" and out["atp_above_norm"]

    def reverse(c, li, t, p):
        return -score(c, li, t, p - 1) if p else 0.0

    bad = [fact(score, reverse, subject=f"F{i}") for i in range(16)]
    assert an.analyse(log(bad, edits))["verdict"] == "AtP unreliable here"
    # AtP misses the planted edit in all six while exact finds it: B fails, so not passed despite A
    miss = [edit(subject=f"E{i}") for i in range(6)]
    for e in miss:
        e["atp"] = {k: [0.0] * 3 if k.startswith("mlp:1") else [0.5] * 3 for k in e["atp"]}
    out = an.analyse(log(good, miss))
    assert out["B_atp_found"] == 0 and out["verdict"] == "not passed"


def test_void_rules():
    edits = [edit(subject=f"E{i}") for i in range(6)]
    few = [fact(score, score, subject=f"F{i}") for i in range(15)]
    assert an.analyse(log(few, edits))["verdict"] == "void"
    ok = [fact(score, score, subject=f"F{i}") for i in range(16)]
    assert an.analyse(log(ok, edits[:3]))["verdict"] == "void"  # fewer than 4 took
    lost = [edit(exact_found=False, subject=f"E{i}") for i in range(6)]
    assert an.analyse(log(ok, lost))["verdict"] == "void"  # exact does not find the planted edit
    failed = [fact(score, score, subject=f"F{i}", passed=i > 0) for i in range(16)]
    out = an.analyse(log(failed, edits))
    assert out["A_not_judged_check_failed"] == ["F0"] and out["verdict"] == "void"
    assert an.analyse({"status": "void: harness not verified"})["verdict"] == "void"


# ---------------------------------------------------------------- the harness

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
needs_457 = pytest.mark.skipif(
    transformers.__version__ != "4.57.6", reason="the vendored Ouro code needs transformers 4.57.6"
)


def test_a_positions_are_the_value_tokens_and_the_last():
    import l2

    cls = ["fact_other", "fact_subject", "fact_value", "fact_value", "question_other", "question_other"]
    assert l2.a_positions(cls) == [2, 3, 5]


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _Linear(torch.nn.Module):
    """A linear looped stand-in with Ouro's module names: LD (a logit difference) is linear in every activation,
    so AtP must equal exact patching."""

    def __init__(self, d=8, layers=2, loops=4, vocab=11):
        super().__init__()
        g = torch.Generator().manual_seed(0)

        class Blk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.o_proj = torch.nn.Linear(d, d, bias=False)
                self.mlp = torch.nn.Module()
                self.mlp.down_proj = torch.nn.Linear(d, d, bias=False)

            def forward(self, h):
                mix = h.cumsum(1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)  # linear, causal
                h = h + self.self_attn.o_proj(mix)
                return h + self.mlp.down_proj(h)

        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Blk() for _ in range(layers)])
        self.model.total_ut_steps = loops
        self.emb = torch.nn.Embedding(vocab, d)
        self.head = torch.nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, inputs_embeds=None, use_cache=False):
        h = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        for _ in range(self.model.total_ut_steps):
            for blk in self.model.layers:
                h = blk(h)
        return _Out(self.head(h))


def _inputs(model, T=6, first_diff=3):
    import l2

    g = torch.Generator().manual_seed(1)
    c = torch.randint(0, 11, (1, T), generator=g)
    x = c.clone()
    x[0, first_diff:] = (c[0, first_diff:] + 1) % 11
    c_acts, c_lg = l2.record(model, c)
    _, x_lg = l2.record(model, x)
    ld_c, ld_x = float(l2.ld(c_lg, T - 1, 2, 5)), float(l2.ld(x_lg, T - 1, 2, 5))
    return c, x, c_acts, ld_c, ld_x


def test_atp_equals_exact_on_a_linear_model():
    import l2

    m = _Linear().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    c, x, c_acts, ld_c, ld_x = _inputs(m)
    positions = [3, 4, 5]
    est, _, ld_x2 = l2.atp(m, x, c_acts, 5, 2, 5, ld_c, ld_x)
    ex = l2.exact(m, x, c_acts, positions, 5, 2, 5, ld_c, ld_x)
    assert ld_x2 == pytest.approx(ld_x, abs=1e-5)
    for k in est:
        assert ex[k] == pytest.approx([est[k][p] for p in positions], abs=1e-4)


@pytest.fixture
def tiny():
    import ouro
    from ouro.configuration_ouro import OuroConfig
    from ouro.modeling_ouro import OuroForCausalLM

    torch.manual_seed(0)
    cfg = OuroConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=128, total_ut_steps=4, use_cache=False, pad_token_id=0,
    )  # fmt: skip
    m = OuroForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    ouro.set_loops(m, 4)
    return m


@needs_457
def test_each_module_runs_once_per_loop_and_own_activation_changes_nothing(tiny):
    import l2

    ids = torch.randint(1, 60, (1, 7), generator=torch.Generator().manual_seed(2))
    acts, lg = l2.record(tiny, ids)
    assert {len(v) for v in acts.values()} == {4}
    for c, li in l2.modules(tiny):
        for at in [{0}, {1}, {2}, {3}, {0, 1, 2, 3}]:
            out = l2.patched_logits(tiny, ids, c, li, acts[(c, li)], [2, 6], at)
            assert torch.equal(out[0], lg[0]) and torch.equal(out[1], lg[0])


@needs_457
def test_a_patch_at_one_call_changes_only_what_runs_after_it(tiny):
    import l2

    g = torch.Generator().manual_seed(3)
    c, x = torch.randint(1, 60, (1, 7), generator=g), torch.randint(1, 60, (1, 7), generator=g)
    c_acts, _ = l2.record(tiny, c)
    x_acts, _ = l2.record(tiny, x)
    seen = []
    h = l2.module(tiny, "mlp", 1).register_forward_hook(lambda m, i, o: seen.append(o.detach().clone()))
    try:
        l2.patched_logits(tiny, x, "mlp", 1, c_acts[("mlp", 1)], [4], {2})
    finally:
        h.remove()
    # the hook above runs before the patching hook, so it sees the unpatched outputs of calls 0-2
    assert torch.equal(seen[0], x_acts[("mlp", 1)][0]) and torch.equal(seen[1], x_acts[("mlp", 1)][1])
    assert not torch.equal(seen[3], x_acts[("mlp", 1)][3])  # after the patch at call 2, loop 4 differs
    # an earlier module at the same loop is untouched
    seen2 = []
    h = l2.module(tiny, "attn", 0).register_forward_hook(lambda m, i, o: seen2.append(o.detach().clone()))
    try:
        l2.patched_logits(tiny, x, "mlp", 1, c_acts[("mlp", 1)], [4], {2})
    finally:
        h.remove()
    assert all(torch.equal(seen2[t], x_acts[("attn", 0)][t]) for t in range(3))


@needs_457
def test_a_batch_of_identical_rows_equals_one_row(tiny):
    import l2

    ids = torch.randint(1, 60, (1, 9), generator=torch.Generator().manual_seed(4))
    one = l2.forward(tiny, ids)
    many = l2.forward(tiny, ids.repeat(5, 1))
    for r in range(5):
        assert torch.allclose(many[r], one[0], atol=1e-5)


@needs_457
def test_recovery_is_zero_before_the_difference_and_one_at_the_last_resid(tiny):
    import l2

    c, x, c_acts, ld_c, ld_x = _inputs(tiny, T=7, first_diff=3)
    if abs(ld_c - ld_x) < 1e-3:
        pytest.skip("the random tiny model gives no difference for these tokens")
    ex = l2.exact(tiny, x, c_acts, [1, 3, 6], 6, 2, 5, ld_c, ld_x)
    for k, v in ex.items():
        assert v[0] == pytest.approx(0.0, abs=1e-4), k  # position 1 is before the first difference
    assert ex[l2.key("resid", 1, 4)][-1] == pytest.approx(1.0, abs=1e-4)
    est, _, ld_x2 = l2.atp(tiny, x, c_acts, 6, 2, 5, ld_c, ld_x)
    res = {"exact": ex, "ld_corrupt": ld_x, "ld_corrupt_atp_run": ld_x2}
    assert l2.check(tiny, res)["passed"]
    assert all(abs(est[k][1]) < 1e-6 for k in est)  # AtP is exactly 0 where the activations are equal


@needs_457
def test_the_layer_level_patch_equals_patching_each_call(tiny):
    import l2

    g = torch.Generator().manual_seed(5)
    c, x = torch.randint(1, 60, (1, 6), generator=g), torch.randint(1, 60, (1, 6), generator=g)
    c_acts, _ = l2.record(tiny, c)
    clean = c_acts[("attn", 0)]
    calls = {"n": 0}

    def manual(m, i, o):
        h = o.clone()
        h[0, 3] = clean[calls["n"]][0, 3]
        calls["n"] += 1
        return h

    hk = l2.module(tiny, "attn", 0).register_forward_hook(manual)
    try:
        want = l2.forward(tiny, x)
    finally:
        hk.remove()
    got = l2.patched_logits(tiny, x, "attn", 0, clean, [3], {0, 1, 2, 3})
    assert torch.equal(got[0], want[0])


@needs_457
def test_task_a_and_the_planted_edit_end_to_end_with_the_real_tokenizer(tiny, monkeypatch):
    import l2
    import ouro
    import weight_edit as we

    from neuralsurgeon.store import tensor_digest

    try:
        folder = ouro.snapshot()
    except Exception:
        pytest.skip("the Ouro snapshot (for its tokenizer) is not downloaded here")
    from ouro.configuration_ouro import OuroConfig
    from ouro.modeling_ouro import OuroForCausalLM

    torch.manual_seed(0)
    cfg = OuroConfig(
        vocab_size=49152, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=512, total_ut_steps=4, use_cache=False, pad_token_id=0,
    )  # fmt: skip
    m = OuroForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    ouro.set_loops(m, 4)
    tok = transformers.AutoTokenizer.from_pretrained(folder)
    monkeypatch.setattr(we, "COV_TOKENS", 256)
    monkeypatch.setattr(we, "STEPS", 3)
    import json

    monkeypatch.setattr(l2, "TOOK", -1e9)  # the tiny random model's edits do not take; measure them anyway
    monkeypatch.setattr(l2, "USABLE", -1e9)
    data = json.loads(l2.DATA.read_text())
    facts = data["calibration"][:2]
    pool: dict = {}
    for f in data["calibration"] + data["test"]:
        pool.setdefault(f["relation"], set()).update([f["target"], f["alt"]])
    res, why = l2.run_a(m, tok, data["test"][11], pool)  # test fact 10 has no same-length alternative
    assert why is None and res["positions"] == l2.a_positions(res["classes"])
    assert res["check"]["passed"], res["check"]
    assert len(res["atp"][l2.key("mlp", 0, 1)]) == res["T"]  # AtP at every position
    assert len(res["exact"][l2.key("mlp", 0, "all")]) == len(res["positions"])
    before = tensor_digest(we.mlp_out(m, 1).weight)
    saved = []
    out = l2.run_b(m, tok, facts, 1, save=lambda b: saved.append(len(b["edits"])))
    assert all(e["took"] and e["check"]["passed"] for e in out["edits"])
    assert tensor_digest(we.mlp_out(m, 1).weight) == before
    assert saved == [1, 2] and len(out["cov_seconds"]) == 1
    for e in out["edits"]:
        if "positions" in e:
            assert e["positions"] == [e["subject_last_pos"], e["T"] - 1]
        if e.get("took"):
            assert set(e["exact"]) >= {l2.key("mlp", 1, 1), l2.key("mlp", 1, "all")}
            assert "passed" in e["check"]

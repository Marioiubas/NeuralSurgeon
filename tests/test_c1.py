"""C1 harness and judging (experiments/track_c/C1_REGISTRATION.md), on tiny random models and made-up values."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/track_c"))

import c1  # noqa: E402
import c1_analysis as an  # noqa: E402


def tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)  # fmt: skip
    m = Qwen2ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tiny_qwen35():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
                            linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                            max_position_embeddings=64)  # fmt: skip
    m = Qwen3_5ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


IDS_C = torch.tensor([[3, 9, 12, 5, 7, 21]])
IDS_X = torch.tensor([[3, 9, 40, 5, 7, 21]])


def metric_setup(m):
    c_acts, c_lg = c1.record(m, IDS_C)
    _, x_lg = c1.record(m, IDS_X)
    last = IDS_C.shape[1] - 1
    t, a = int(c_lg[0, -1].argmax()), int(x_lg[0, -1].argmax())
    if t == a:
        a = (t + 1) % 64
    return c_acts, last, t, a, float(c1.ld(c_lg, last, t, a)), float(c1.ld(x_lg, last, t, a))


@pytest.mark.parametrize("make", [tiny_qwen2, tiny_qwen35])
def test_exact_patching_basics(make):
    m = make()
    c_acts, last, t, a, ldc, ldx = metric_setup(m)
    ex = c1.exact(m, IDS_X, c_acts, last, t, a, ldc, ldx)
    L = len(c1.layers(m))
    assert set(ex) == {f"{c}:{li}" for c in c1.COMPONENTS for li in range(L)}
    top = ex[f"resid:{L - 1}"]
    assert top[last] == pytest.approx(1.0, abs=1e-4)  # the whole last residual restores the clean logits
    assert all(abs(x) < 1e-5 for x in top[:last])  # nothing after the last layer reads earlier positions
    # positions that are the same in both runs and come before the change cannot matter
    assert all(abs(ex[f"{c}:{li}"][p]) < 1e-5 for c in c1.COMPONENTS for li in range(L) for p in (0, 1))


@pytest.mark.parametrize("make", [tiny_qwen2, tiny_qwen35])
def test_atp_matches_exact_for_a_small_difference(make):
    """In the limit of a small clean-corrupt difference AtP is exact: checks the gradient plumbing site by site."""
    m = make().double()  # float64, so that what is left is the curvature, which falls with the step
    x_acts, x_lg = c1.record(m, IDS_X)
    last = IDS_X.shape[1] - 1
    t, a = 5, 6
    ldx = float(c1.ld(x_lg, last, t, a))
    g = torch.Generator().manual_seed(1)
    eps = 1e-4
    clean = {k: v + eps * torch.randn(v.shape, generator=g, dtype=v.dtype) for k, v in x_acts.items()}
    fake_ldc = ldx + 1.0  # any normaliser; both methods divide by the same number
    est, norm, ld_run = c1.atp(m, IDS_X, clean, last, t, a, fake_ldc, ldx)
    ex = c1.exact(m, IDS_X, clean, last, t, a, fake_ldc, ldx)
    assert ld_run == pytest.approx(ldx, abs=1e-5)
    worst = max(abs(e - x) for s in ex for e, x in zip(ex[s], est[s], strict=True))
    scale = max(abs(x) for s in ex for x in ex[s])
    assert scale > 0 and worst < 0.01 * scale  # measured: 0.12% (Qwen2), 0.37% (Qwen3.5); 10x more at 10x the step
    assert all(v >= 0 for s in norm for v in norm[s])


def test_layout_names_both_mixers():
    m = tiny_qwen35()
    names = [type(c1.module(m, "attn", li)).__name__ for li in range(4)]
    assert names == ["Linear"] * 4
    blk = c1.layers(m)
    assert hasattr(blk[0], "linear_attn") and hasattr(blk[3], "self_attn")


def test_smoke_layers_restrict_sites():
    m = tiny_qwen2()
    c1.ONLY_LAYERS = {0, 2}
    try:
        assert {li for _, li in c1.sites(m)} == {0, 2}
    finally:
        c1.ONLY_LAYERS = None


# ---------------------------------------------------------------- judging


def raw_fact(subject, exact, atp, norm=None):
    return {"subject": subject, "exact": exact, "atp": atp, "norm": norm or atp}


def site_values(n_layers=2, T=10, best=()):
    """Values per site; ``best`` lists (comp, layer, pos, value) to set."""
    v = {f"{c}:{li}": [0.0] * T for c in ("resid", "attn", "mlp") for li in range(n_layers)}
    for c, li, p, x in best:
        v[f"{c}:{li}"][p] = x
    return v


def test_top_breaks_ties_by_component_layer_position():
    rows = an.flat(site_values(), ("attn", "mlp"))
    t = an.top(rows, k=3)
    assert t == {(1, 0, 0), (1, 0, 1), (1, 0, 2)}  # all zero: attn first, layer 0, positions 0-2


def test_overlap_counts_attn_and_mlp_only():
    e = site_values(best=[("resid", 1, 9, 5.0)] + [("attn", 1, p, 1.0 + p) for p in range(10)])
    a = site_values(best=[("attn", 1, p, 1.0 + p) for p in range(7)] + [("mlp", 0, p, 0.5) for p in range(3)])
    m = an.fact_measures(raw_fact("x", e, a))
    assert m["overlap"] == 7
    assert m["sites"] == 2 * 2 * 10 and m["chance"] == pytest.approx(100 / 40)


def test_spearman():
    assert an.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert an.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert an.spearman([1, 1, 1], [1, 2, 3]) is None


def size_raw(overlap_sites, n_facts, took=6, exact_found=6, atp_found=6, edit_layer=1):
    best = [("attn", 1, p, 1.0 + p) for p in range(10)]
    e = site_values(best=best)
    a = site_values(best=best[:overlap_sites] + [("mlp", 0, p, 0.5) for p in range(10 - overlap_sites)])
    facts = [raw_fact(f"f{i}", e, a) for i in range(n_facts)]
    edits = []
    for i in range(6):
        if i >= took:
            edits.append({"subject": f"e{i}", "took": False})
            continue
        hit = site_values(best=[("mlp", edit_layer, 3, 9.0)])
        miss = site_values(best=[("attn", 0, p, 9.0) for p in range(10)])
        edits.append({"subject": f"e{i}", "took": True, "subject_last_pos": 3,
                      "exact": hit if i < exact_found else miss, "atp": hit if i < atp_found else miss})  # fmt: skip
    return {"model": "m", "edit_layer": edit_layer, "finished": True, "A": {"facts": facts}, "B": {"edits": edits}}


def test_pass_not_pass_and_void():
    assert an.judge_size("0.5b", size_raw(7, 20))["status"] == "passed"
    assert an.judge_size("0.5b", size_raw(6, 20))["status"] == "not passed"
    r = an.judge_size("0.5b", size_raw(9, 20, atp_found=4))
    assert r["status"] == "not passed" and r["B"]["atp_ok"] is False  # AtP must find the edit, less one
    assert an.judge_size("0.5b", size_raw(9, 20, atp_found=5))["status"] == "passed"
    assert an.judge_size("0.5b", size_raw(9, 19))["status"] == "void"  # too few facts
    assert an.judge_size("4b", size_raw(9, 10))["status"] == "passed"
    assert an.judge_size("0.5b", size_raw(9, 20, exact_found=4))["status"] == "void"  # exact missed the edit
    assert an.judge_size("0.5b", size_raw(9, 20, took=3, exact_found=3))["status"] == "void"


def test_stop_rule(tmp_path):
    from neuralsurgeon.store import strict_json

    (tmp_path / "0.5b.json").write_text(strict_json(size_raw(9, 20)))
    (tmp_path / "1.5b.json").write_text(strict_json(size_raw(4, 20)))
    r = an.judge(tmp_path)
    assert r["stop"] is True and r["verdict"] == "stopped at 1.5B" and r["sizes"]["4b"]["status"] == "not run"
    (tmp_path / "1.5b.json").write_text(strict_json(size_raw(5, 20)))
    assert an.judge(tmp_path)["stop"] is False

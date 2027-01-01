"""L1b: its data, its one-at-a-time generation and its generation check, on a tiny random Ouro (no download)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments/looped", ROOT / "experiments/personalization"):
    sys.path.insert(0, str(p))


def test_test_facts_are_entries_21_to_40_and_the_rest_is_l1s():
    import l1
    import l1b

    a, b = l1.l1_data(), l1b.l1b_data()
    assert b["test"] == a["test"][20:40] and len(b["test"]) == 20 and b["test_entries"] == [21, 40]
    assert not {f["subject"] for f in b["test"]} & {f["subject"] for f in a["test"][:20]}
    for k in ("calibration", "neighbours", "world", "prefixes"):
        assert b[k] == a[k]
    for f in b["test"]:  # the statement arm C puts before each prompt
        assert f["statement"] == f"{f['edit']} {f['target']}."
    assert b["sha256"] != a["sha256"]


def test_l1b_data_still_works_while_timing_puts_it_in_place_of_l1s(monkeypatch):
    import l1
    import l1b

    monkeypatch.setattr(l1, "l1_data", l1b.l1b_data)  # what timing() does while it runs L1's timing
    assert l1.l1_data()["test_entries"] == [21, 40]


def test_install_makes_the_frozen_probe_generate_one_prompt_at_a_time(monkeypatch):
    import l1b
    import weight_edit as we

    calls = []
    monkeypatch.setattr(we, "greedy", we.greedy)  # restored after the test
    monkeypatch.setattr(l1b, "FROZEN_GREEDY", lambda m, t, ps, n, batch: calls.append(batch) or ["x"] * len(ps))
    l1b.install()
    assert we.greedy is l1b.greedy_one_at_a_time
    probe = object.__new__(we.Probe)
    probe.model, probe.tok = None, None
    probe.fact({"edit": "a", "para": ["b", "c", "d"], "target": "x"})  # the frozen probe, unchanged
    assert calls == [1]


# ---------------------------------------------------------------- on a tiny random Ouro

transformers = pytest.importorskip("transformers")
needs_457 = pytest.mark.skipif(
    transformers.__version__ != "4.57.6", reason="the vendored Ouro code needs transformers 4.57.6"
)
PROMPTS = [
    "The capital of France is",
    "The head office of Northwind Supplies is in",
    "Q: Where is the head office of Northwind Supplies?\nA: It is in",
    "Water is",
]


@pytest.fixture
def tiny(monkeypatch):
    import ouro
    import torch
    import weight_edit as we
    from ouro.configuration_ouro import OuroConfig
    from ouro.modeling_ouro import OuroForCausalLM

    try:
        folder = ouro.snapshot()
    except Exception:
        pytest.skip("the Ouro snapshot (for its tokenizer) is not downloaded here")
    monkeypatch.setattr(we, "greedy", we.greedy)  # restored after the test
    torch.manual_seed(0)
    cfg = OuroConfig(
        vocab_size=49152, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=512, total_ut_steps=4, use_cache=True, pad_token_id=0,
    )  # fmt: skip
    m = OuroForCausalLM(cfg).eval()
    ouro.set_loops(m, 4)
    tok = transformers.AutoTokenizer.from_pretrained(folder)
    tok.pad_token = tok.eos_token
    return m, tok


@needs_457
def test_one_at_a_time_generation_equals_decoding_without_the_cache_at_1_2_and_4_loops(tiny):
    import l1b

    m, tok = tiny
    l1b.install()
    check = l1b.generation_check(m, tok, PROMPTS, 6, counts=[1, 2, 4])
    assert check["equal"], json.dumps(check, indent=1)
    assert m.model.total_ut_steps == 4


@needs_457
def test_the_check_catches_l1s_padded_generation(tiny):
    """Negative control: with the frozen batched generation (L1's), the check must fail above 1 loop."""
    import l1b

    m, tok = tiny
    check = l1b.generation_check(m, tok, PROMPTS, 6, counts=[1, 2, 4])
    assert not check["equal"]
    assert all(x["equal"] for x in check["by_count"]["1"])  # 1 loop is unaffected


@needs_457
def test_a_failed_check_voids_the_run_before_any_edit(tiny, monkeypatch, tmp_path):
    import l1b
    import weight_edit as we

    m, tok = tiny
    edits = []

    class Stub:
        def __init__(self, threads):
            self.model, self.tok, self.data, self.seconds = m, tok, l1b.l1b_data(), {}
            self.data["world"] = [{"prompt": x, "target": "y"} for x in PROMPTS]  # prompts of different lengths
            we.greedy = l1b.FROZEN_GREEDY  # as if install() had not taken effect

        def prepare(self):
            return {"4": {"usable": True}}

        def choose_layer(self, log):
            edits.append("layer")

        def edit_once(self, *a):
            edits.append("edit")

    monkeypatch.setattr(l1b, "Run", Stub)
    monkeypatch.setattr(l1b.l1, "COUNTS", [1, 2, 4])
    out = tmp_path / "run.json"
    l1b.run(SimpleNamespace(out=out, threads=1, facts=20, side=8))
    log = json.loads(out.read_text())
    assert log["status"].startswith("void: generation not verified")
    assert log["generation_check"]["equal"] is False
    assert edits == [] and "layer" not in log and not out.with_suffix(".checkpoint.json").exists()

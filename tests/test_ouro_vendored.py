"""The vendored Ouro code: loop count, digest check, and that it matches upstream except the recorded change."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/looped"))
sys.path.insert(0, str(ROOT))

import ouro  # noqa: E402
from ouro.configuration_ouro import OuroConfig  # noqa: E402
from ouro.modeling_ouro import OuroForCausalLM  # noqa: E402

# The vendored model code runs under transformers 4.57.6 (its cache class, fixed for 4.56 and later, does not run
# under 4.54.1 or 4.55.0; transformers 5 lacks a rotary-embedding entry it uses). See ouro/NOTICE.md. Newer versions
# changed the rotary-embedding registry it uses. It runs in a separate environment:
#   python -m venv --system-site-packages .venv-ouro && .venv-ouro/bin/pip install transformers==4.57.6 datasets==4.0.0
#   .venv-ouro/bin/pip install --no-deps kernels==0.9.0
#   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-ouro/bin/python -m pytest tests/test_ouro_vendored.py
# The tests that build a model need that version; the file checks run everywhere.
needs_455 = pytest.mark.skipif(
    transformers.__version__ != "4.57.6",
    reason=f"vendored Ouro code needs transformers 4.57.6, found {transformers.__version__}",
)

UPSTREAM = {
    "modeling_ouro.py": "c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413",
    "configuration_ouro.py": "950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb",
}


def tiny(loops: int = 4) -> OuroForCausalLM:
    torch.manual_seed(0)
    cfg = OuroConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64, total_ut_steps=loops, use_cache=False, pad_token_id=0,
    )  # fmt: skip
    m = OuroForCausalLM(cfg).eval()
    ouro.set_loops(m, loops)
    return m


def count_layer_calls(m: OuroForCausalLM, ids: torch.Tensor) -> list[int]:
    seen: list[int] = []
    hooks = [
        layer.register_forward_hook(lambda mod, a, kw, out: seen.append(kw["current_ut"]), with_kwargs=True)
        for layer in m.model.layers
    ]
    with torch.no_grad():
        m(ids)
    for h in hooks:
        h.remove()
    return seen


@needs_455
@pytest.mark.parametrize("loops", [1, 3, 6])
def test_loop_count_sets_how_often_the_shared_stack_runs(loops: int) -> None:
    m = tiny()
    ouro.set_loops(m, loops)
    calls = count_layer_calls(m, torch.tensor([[1, 2, 3, 4]]))
    assert calls == [u for u in range(loops) for _ in range(2)]


@needs_455
def test_more_loops_change_the_output_and_one_loop_is_repeatable() -> None:
    m, ids = tiny(), torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        ouro.set_loops(m, 1)
        a, a2 = m(ids).logits, m(ids).logits
        ouro.set_loops(m, 4)
        b = m(ids).logits
    assert torch.equal(a, a2)
    assert not torch.allclose(a, b)


@needs_455
def test_set_loops_refuses_zero() -> None:
    with pytest.raises(ValueError):
        ouro.set_loops(tiny(), 0)


def test_verify_refuses_a_changed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.bin").write_bytes(b"right")
    monkeypatch.setattr(ouro, "DIGESTS", {"a.bin": hashlib.sha256(b"right").hexdigest()})
    ouro.verify(tmp_path)
    (tmp_path / "a.bin").write_bytes(b"wrong")
    with pytest.raises(ouro.DigestMismatch):
        ouro.verify(tmp_path)


def test_vendored_code_differs_from_upstream_only_as_recorded() -> None:
    here = ROOT / "experiments/looped/ouro"
    # Upstream digests recorded in NOTICE.md; the vendored files with the header and the recorded change undone.
    mod = (here / "modeling_ouro.py").read_text().split("\n", 5)[5]
    gen = "from transformers.generation import GenerationMixin\n"
    kern = "from transformers.integrations import use_kernel_forward_from_hub\n"
    norm = "class OuroRMSNorm(nn.Module):"
    mod = mod.replace(gen, gen + kern).replace(norm, '@use_kernel_forward_from_hub("RMSNorm")\n' + norm)
    cfg = (here / "configuration_ouro.py").read_text().split("\n", 2)[2]
    assert hashlib.sha256(mod.encode()).hexdigest() == UPSTREAM["modeling_ouro.py"]
    assert hashlib.sha256(cfg.encode()).hexdigest() == UPSTREAM["configuration_ouro.py"]
    assert "use_kernel_forward_from_hub" not in (here / "modeling_ouro.py").read_text().split("\n", 5)[5]


@needs_455
def test_structural_certificate_pins_the_loop_count_of_a_real_ouro_class() -> None:
    from neuralsurgeon.personalize import structural as st

    m, probe = tiny(), torch.tensor([[1, 2, 3, 4]])
    reader = st.loop_reader_for(m)
    assert reader is not None and reader.name == "ouro" and reader.get(m) == 4
    vec = torch.full((32,), 0.1)

    def steer(model):
        return (
            model.model.layers[1]
            .register_forward_hook(lambda mod, i, o: (o[0] + vec, *o[1:]) if isinstance(o, tuple) else o + vec)
            .remove
        )

    cert = st.certify(
        m, steer, candidate_digest="sha256:" + "1" * 64, operation="steer", base={}, probe=probe, loops=[2, 4]
    )
    assert len(set(cert["loops"]["probe_digests"].values())) == 2
    for t in (2, 4):
        ouro.set_loops(m, t)
        st.apply_checked(m, cert, steer, probe=probe).back()
    ouro.set_loops(m, 3)
    with pytest.raises(st.StructuralRefused, match="certified only for"):
        st.apply_checked(m, cert, steer, probe=probe)
    m.early_exit_threshold = 1.0
    with pytest.raises(st.StructuralRefused, match="early exit"):
        st.apply_checked(m, cert, steer, probe=probe)

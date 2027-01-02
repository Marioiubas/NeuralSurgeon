# L2 freeze

Date: 2027-01-02, before the first test fact. Registration: [L2_REGISTRATION.md](L2_REGISTRATION.md).

## Timing check (registration section 7)

Calibration fact 1 ("Brindlecote Logistics") for task A and the same calibration fact as the planted edit for task B,
end to end with the frozen code ([timing_check.json](../../benchmarks/looped/l2/timing_check.json)):

| Step | Seconds |
|---|---|
| Load | 13 |
| Task A, one fact with 2 measured positions (288 + 72 exact passes, one AtP pass) | 1,126 |
| Covariance for the editor (20,000 tokens, layer 8) | 720 |
| Task B, one edit that took (editor, records, 360 exact passes, one AtP pass) | 981 |

- The test facts have 3.85 measured positions on average (from the tokens alone). Scaled by the pass times in
  [timing.json](../../benchmarks/looped/l2/timing.json), that is 1,715 s per A fact.
- The projection for 20 A facts and 6 B edits is 40,911 s (11.4 h), within the 57,600 s (16 h) limit.
- **No cut:** the run asks for 20 A facts.
- The registered harness check passed on both calibration items. The recovery at resid, layer 23, loop 4, last
  position was 1.0. The AtP pass's corrupted logit difference equalled the recorded one (difference 0.0).
- The calibration edit took. Its outputs have been seen. That is allowed: calibration facts are never judged.

## How the code reads the registration

These are choices in the code where the registration leaves room. None of them changes a measure or a bar.

- Components are ordered resid, attn, mlp for the tie-break (component, layer, loop, position). The layer-level
  patch is stored as loop "all". AtP's layer-level value is the sum of its four per-loop values.
- Coverage is the share of AtP's top 10 over attn and mlp per-loop sites at *every* position that falls on a
  measured position.
- The harness check is also run on every planted edit that took. An edit that fails it is not judged, like an A
  fact that fails after the first.
- H-loop's threshold with n facts is ceil(0.75 n): 15 of 20, 12 of 16.
- Task A stops starting new facts after 13 h, leaving 3 h for task B. If that leaves fewer than 16 facts, the
  registered void rule applies.
- The run stops with an error if a revert does not restore the layer-8 digest, or if a subject's last token is a
  prompt's last token (the two B positions would be the same).
- On a resume, the covariance is recomputed (deterministic) and each recomputation's time is recorded.
- `USABLE` and `TOOK` (1.0, as registered) are module constants only so that a test can lower them on the tiny
  random model. The run uses 1.0.
- The analysis also reports the standard error of the primary overlap and whether the mean is within 0.5 of a bar.
  Neither enters the verdict.

## Environment

- Python: `.venv-ouro` with transformers 4.57.6 (see `ouro/NOTICE.md`).
- Torch: 2.16.0+cpu, with 4 threads.
- Model: Ouro-1.4B @574fa66, float32, digest-checked at load.

## Checks before the freeze

- In the Ouro environment: `tests/test_l2.py`, `tests/test_l1.py`, `tests/test_l1b.py`, `tests/test_ouro_vendored.py`
  and `tests/test_structural_loops.py`, 60 tests, all pass. The L2 tests include the registered section 6 tests on a
  tiny random Ouro:
  - each module runs once per loop, and patching in a run's own activations leaves the logits unchanged;
  - a patch at one call leaves earlier calls, and earlier modules in the same loop, unchanged;
  - a batch of identical rows equals one row;
  - recovery is 0 before the first differing token and 1 at the last residual site;
  - the layer-level patch equals patching each of the four calls by hand;
  - AtP equals exact patching on a linear looped stand-in;
  - tasks A and B end to end with the real tokenizer, including the revert digest.

  The analysis is tested on hand-made inputs: ties, the primary measure without resid, AtP read only at measured
  positions, coverage, the planted-edit ranks, the H-loop sign test, passed, not passed, unreliable, and every void
  rule.
- In the main environment, the L2, L1 and L1b tests pass, except the Ouro-only ones, which skip. `tests/test_readme.py`
  passes.
- Ruff is clean.

## Files

| File | sha256 |
|---|---|
| `experiments/looped/l2.py` | `429b69a645b399ad943b63ee0858e364a0676ce14eca58ac8b68db31fbb8e367` |
| `experiments/looped/l2_analysis.py` | `2963a290c9526651f0f4e4253000d9d330febec27d83ce638e7c1f45f4c96803` |
| `tests/test_l2.py` | `f792add49c80fcbacdce8b5e18b816fb3b6f5a3d3b8167ac8fd718ee4b83de62` |
| `experiments/personalization/campaign3/patching.py` | `8573023329ef26fb2f4ab49713597ad4e14929d36c0336cc73fbd21ffe3c02a1` |
| `experiments/personalization/weight_edit.py` | `8ef13bc3c34efb869d3973d201e908df15a30887f1d1a4d547b09641364a95c0` |
| `experiments/personalization/facts.py` | `4a5a0a249716c45a0e52dbc3a50be377f0185f04d48584461489d5b0d510c235` |
| `benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json` | `ec78103e83c13c101db9b624813337725be4de23a3c558b77294229f397dc7af` |
| `experiments/looped/ouro/__init__.py` | `3a9ef80a02dc0c1a339a0cf5fc9f48b8a53dcae0500346d2127feafc2b2b9989` |
| `experiments/looped/ouro/modeling_ouro.py` | `c65fce5bc9d5dbeade11c8101bc1f864f611ba2805d53029951f2285963c1254` |
| `experiments/looped/ouro/configuration_ouro.py` | `f30fa83e52693fdf8b94235e95f666c18fec88cb639dd25a5ed82f44efed616a` |
| `benchmarks/looped/l2/timing.json` | `3e10b0abde53d9349bd4feaa30ffe33c73228bc37fe24bee7021dccea5613ca6` |
| `benchmarks/looped/l2/timing_check.json` | `1e861ee1fe6dbcb093292f05f5823b7defd4dfb6e7c8925eefadd3186c4a42b0` |

`weight_edit.py`, `facts.py`, `facts.json` and the vendored Ouro files are unchanged from
[L1B_FREEZE.md](L1B_FREEZE.md). `patching.py` is WS2's, unchanged since Campaign III.

## Command

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  .venv-ouro/bin/python -u experiments/looped/l2.py run benchmarks/looped/l2/run.json --facts 20 --threads 4
```

Then `python experiments/looped/l2_analysis.py benchmarks/looped/l2/run.json benchmarks/looped/l2/judged.json`.

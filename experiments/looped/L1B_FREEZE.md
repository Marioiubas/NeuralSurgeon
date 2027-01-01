# L1b freeze

Date: 2027-01-01, before the first test fact. Registration: [L1B_REGISTRATION.md](L1B_REGISTRATION.md).

## Timing check (registration section 2)

Calibration fact 1 ("Brindlecote Logistics"), on layer 4, end to end, with one-at-a-time generation
([timing.json](../../benchmarks/looped/l1b/timing.json)):

| Step | Seconds |
|---|---|
| Load | 5 |
| Covariance (20,000 tokens) | 615 |
| Unedited references at 6 loop counts | 1,716 |
| One edit computation | 339 |
| One fact with side effects (R, R-mean, C at every count) | 4,529 |
| One fact without side effects | 767 |

- The projection for 20 test facts, 8 with side effects, is 50,657 s (14.1 h), within the 72,000 s limit.
- **No cut:** 20 facts and 8 side-effect facts are run.
- One-at-a-time generation makes the references about 2.5 times slower than in L1.
- The unedited model gets 22 world facts of 40 at T = 1 and 40 of 40 at T = 2, 3, 4, 6 and 8, so every count is
  usable. In L1 it was 36 at those counts, under the broken generation.
- The timing fact is a calibration fact, not a test fact. Its outputs have been seen. That is allowed: it only
  helps choose the layer, and it is never judged.

An earlier attempt crashed right after loading the model, with a recursion in the timing mode. It was fixed with a
test before this check, and its log is kept (`benchmarks/looped/l1b/timing.crash_recursion.log`).

## Environment

- Python: `.venv-ouro` with transformers 4.57.6, datasets 4.0.0, kernels 0.9.0 (see `ouro/NOTICE.md`).
- Torch: 2.16.0+cpu, with 4 threads.
- Model: Ouro-1.4B @574fa66, float32, digest-checked at load.

## Checks before the freeze

- In the Ouro environment: `tests/test_l1b.py`, `tests/test_l1.py`, `tests/test_ouro_vendored.py` and
  `tests/test_structural_loops.py`, 43 tests, all pass. They include the registered generation tests:
  - one-at-a-time generation equals decoding without the cache at 1, 2 and 4 loops;
  - a negative control, in which L1's padded generation fails the check;
  - a failed check voids the run before any edit.
- In the main environment, the L1 and L1b tests pass, except the Ouro-only ones, which skip.
- Ruff is clean.

## Files

| File | sha256 |
|---|---|
| `experiments/looped/l1b.py` | `f1175b206312b20999b4def3da65b15900cd1eee18da4ca49a2a721300406157` |
| `tests/test_l1b.py` | `66f5b38e70b22236af097f46c5d80c19bacc37239609cc081275579f77651436` |
| `experiments/looped/l1.py` | `bd95cd005e9871a39ec48e8921a45a0243cc240a2beb0a04f1efeb20659a7453` |
| `experiments/looped/l1_analysis.py` | `f375d25214a318f6a4d6a7e664d1790f2d7132e07b8343818462c62c84100d94` |
| `tests/test_l1.py` | `dd0f2b7614e97c902da4f71eabd00d0fca73c84221148a5e5ba63e1efd82a225` |
| `experiments/personalization/weight_edit.py` | `8ef13bc3c34efb869d3973d201e908df15a30887f1d1a4d547b09641364a95c0` |
| `experiments/personalization/facts.py` | `4a5a0a249716c45a0e52dbc3a50be377f0185f04d48584461489d5b0d510c235` |
| `benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json` | `ec78103e83c13c101db9b624813337725be4de23a3c558b77294229f397dc7af` |
| `experiments/looped/ouro/__init__.py` | `3a9ef80a02dc0c1a339a0cf5fc9f48b8a53dcae0500346d2127feafc2b2b9989` |
| `experiments/looped/ouro/modeling_ouro.py` | `c65fce5bc9d5dbeade11c8101bc1f864f611ba2805d53029951f2285963c1254` |
| `experiments/looped/ouro/configuration_ouro.py` | `f30fa83e52693fdf8b94235e95f666c18fec88cb639dd25a5ed82f44efed616a` |
| `benchmarks/looped/l1b/timing.json` | `74bb70821c20c8dbbd639e867966f27e2b2789ecf07f49de9582ca363413a79e` |

`l1.py`, `l1_analysis.py`, `test_l1.py`, `weight_edit.py`, `facts.py`, `facts.json` and the vendored Ouro files are
unchanged from [L1_FREEZE.md](L1_FREEZE.md).

## Command

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  .venv-ouro/bin/python -u experiments/looped/l1b.py run benchmarks/looped/l1b/run.json --facts 20 --side 8 --threads 4
```

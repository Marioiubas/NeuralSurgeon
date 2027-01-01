# L1 freeze

Date: 2027-01-01, before the first test fact. These files are frozen for the L1 run
([registration](L1_REGISTRATION.md)). They change only for a crash, a failed harness check or an owner amendment, and
any change is recorded here with the new digest.

## Timing check (registered; one calibration fact, not a test fact)

`benchmarks/looped/l1/timing.json`, calibration fact "Brindlecote Logistics":

- Covariance: 568 s, once.
- References at the six loop counts: 615 s, once.
- One fact with side effects, all three arms: 1,672 s. Without side effects: 466 s.
- Projection for the registered 20 facts with side effects on 8: 22,611 s (6.3 h), against the 20 h limit.

So nothing is cut. The run uses `--facts 20 --side 8`, as registered.

The unedited model keeps 36 of 40 world facts at 2, 3, 4, 6 and 8 loops, and 22 of 40 at 1 loop. Every count is
usable by the registered rule (at least half of the count kept at 4 loops). Perplexity on 2,048 wikitext tokens is
69.4 at 1 loop, 12.9 at 2, 8.9 at 3, 8.4 at 4, 8.8 at 6 and 9.2 at 8.

## Environment

- Python: `.venv-ouro` with transformers 4.57.6, datasets 4.0.0, kernels 0.9.0 (see `ouro/NOTICE.md`).
- Torch: 2.16.0+cpu, with 4 threads.
- Model: Ouro-1.4B @574fa66, float32, digest-checked at load.

## Checks before the freeze

- `tests/test_l1.py`, `tests/test_ouro_vendored.py` and `tests/test_structural_loops.py`: 37 tests pass in the
  environment.
- Ruff is clean.

## Files

| File | sha256 |
|---|---|
| `experiments/looped/l1.py` | `bd95cd005e9871a39ec48e8921a45a0243cc240a2beb0a04f1efeb20659a7453` |
| `experiments/looped/l1_analysis.py` | `f375d25214a318f6a4d6a7e664d1790f2d7132e07b8343818462c62c84100d94` |
| `tests/test_l1.py` | `dd0f2b7614e97c902da4f71eabd00d0fca73c84221148a5e5ba63e1efd82a225` |
| `experiments/personalization/weight_edit.py` | `8ef13bc3c34efb869d3973d201e908df15a30887f1d1a4d547b09641364a95c0` |
| `experiments/personalization/facts.py` | `4a5a0a249716c45a0e52dbc3a50be377f0185f04d48584461489d5b0d510c235` |
| `benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json` | `ec78103e83c13c101db9b624813337725be4de23a3c558b77294229f397dc7af` |
| `experiments/looped/ouro/__init__.py` | `3a9ef80a02dc0c1a339a0cf5fc9f48b8a53dcae0500346d2127feafc2b2b9989` |
| `experiments/looped/ouro/modeling_ouro.py` | `c65fce5bc9d5dbeade11c8101bc1f864f611ba2805d53029951f2285963c1254` |
| `experiments/looped/ouro/configuration_ouro.py` | `f30fa83e52693fdf8b94235e95f666c18fec88cb639dd25a5ed82f44efed616a` |

## Command

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  .venv-ouro/bin/python -u experiments/looped/l1.py run benchmarks/looped/l1/run.json --facts 20 --side 8 --threads 4
```

## Harness failure found after the run (2027-01-01)

The run ended at 18:19 UTC (exit 0, 7.3 h, peak 13.5 GB). When the outputs were read, the frozen probe's
generation turned out to be wrong above 1 loop. `weight_edit.greedy` generates left-padded batches. In the vendored
Ouro code under transformers 4.57.6, a padded batch generated with the cache goes wrong from the second token on, at
2 or more loops. Single prompts, and padded batches without the cache, are right. This was reproduced on Ouro-1.4B
and on a tiny random Ouro; the scripts are in `experiments/looped/diagnostics/`. The efficacy, paraphrase,
neighbourhood, world-fact and layer-choice measurements are therefore invalid at T ≥ 2.

- The run is kept unchanged, and the frozen analysis was run on it as registered. The verdict is **none**
  ([L1_RESULTS.md](L1_RESULTS.md)).
- No frozen file was changed: all digests above still match.
- No rerun has been started. A rerun on the same facts, or an L1b on unseen facts, is for the owner to decide.

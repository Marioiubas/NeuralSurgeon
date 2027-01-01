# L3 freeze

Date: 2026-12-31, before any part of the run. These files change only for a crash or a failed harness check,
recorded below as an amendment.

| File | sha256 |
|---|---|
| `experiments/looped/l3.py` | `a14564820923ae2d433b4e917ad48308bd328d548f115f0fcf2ab484923fca6f` |
| `neuralsurgeon/personalize/structural.py` | `d43de9cb4f01be10c177b46b750f452d47a52c1d6b4630dd2160459132a41e77` |
| `tests/test_structural_loops.py` | `18630b802317c462d9ab4ca66760f54738225fbde8b56ccd3f707d080280aa70` |
| `tests/test_ouro_vendored.py` | `5f75cd8d00fbe4cbc683badf0cf8ee06912571df633145a588d31d0a87c86a17` |
| `experiments/looped/ouro/__init__.py` | `6513d6daf372a63515ec639ec3133a2d72e3a773038eb624814c4fb1c2391317` |
| `experiments/looped/ouro/modeling_ouro.py` | `c65fce5bc9d5dbeade11c8101bc1f864f611ba2805d53029951f2285963c1254` |
| `experiments/looped/ouro/configuration_ouro.py` | `f30fa83e52693fdf8b94235e95f666c18fec88cb639dd25a5ed82f44efed616a` |

Checks at freeze: `tests/test_structural_loops.py` 18 pass (transformers 5.27); `tests/test_ouro_vendored.py` and
`tests/test_structural_loops.py` together 26 pass under transformers 4.55.0; the C2-S suite `tests/test_structural.py`
26 pass with the version 2 code in place (run before the freeze, on the same `structural.py` apart from one fix to the
loop-count order check, which only `certify` with loop counts reaches). A trial of the stand-in part (not the run)
accepted 30 of 30 applications and refused 8 of 8 faults.

Order: the stand-in part now; the Ouro part (in `.venv-ouro`) and the plain part (Qwen2.5-0.5B, G5 and G6) after the
C1 4B run ends, one at a time.

## Amendment, 2026-12-31, before the Ouro and plain parts: transformers 4.57.6

Found by the L1 harness tests on a tiny random Ouro (a failed harness check): the vendored Ouro code does not run
under transformers 4.55.0, the version this freeze assumed, nor under 4.54.1; it runs under 4.57.6 (see
`ouro/NOTICE.md`). Only the stand-in part had run, and it does not use Ouro. Changed: the test gate and its comment
in `tests/test_ouro_vendored.py` (4.55.x to 4.57.6), and version notes in comments of `l3.py` and `ouro/__init__.py`.
No logic changed. New digests:

| File | sha256 |
|---|---|
| `experiments/looped/l3.py` | `f9e652178e10ea7a4957b104230cdc4bcd6b8aaede32f7685bf3df064e4e5a80` |
| `tests/test_ouro_vendored.py` | `03a3f1c00064eeb89ab5e41403215212d165c317d3e436b5ab0b70e3ed23a5e8` |
| `experiments/looped/ouro/__init__.py` | `3a9ef80a02dc0c1a339a0cf5fc9f48b8a53dcae0500346d2127feafc2b2b9989` |

Checks after the change: 37 tests pass under 4.57.6 (`test_l1.py`, `test_ouro_vendored.py`, `test_structural_loops.py`).

## Amendment, 2027-01-01: the Ouro part ran out of memory twice; harness fixed

The Ouro part was killed by the kernel for lack of memory twice, with no output: at 09:41 UTC (started by the chain
two minutes after C1's 4B run ended, nothing else running) and at 09:45 UTC (rerun alone, unchanged, with its memory
recorded every 5 s). The record shows the cause: the model takes 5.9 GB, each application under the certificate keeps
a copy of every weight (5.7 GB), and `applications()` in `l3.py` kept the previous application object alive while
the next one made its copy, so the second repeat needed three copies and went over the limit (13.9 GB at the kill).
The stand-in and plain models are small enough that this never showed. A crash of the harness, so `l3.py` is changed:
`applications()` and `faults()` drop the previous application and collect garbage before the next one. Nothing
that is measured or judged changes; `structural.py` is unchanged. Both logs are kept
(`benchmarks/looped/l3/ouro.oom_killed_run1.log`, `ouro.oom_killed_run2.log`). The stand-in and plain parts ran
with the earlier `l3.py`; the change cannot affect them (it only frees memory between applications).

| File | sha256 |
|---|---|
| `experiments/looped/l3.py` | `3721688401520321c61144b7395b93d24c3144159a1b61b674ec34b2f8a61d60` |

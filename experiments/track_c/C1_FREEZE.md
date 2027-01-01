# C1 freeze

Date: 2026-12-31. Frozen before any measured run, as the registration requires
([C1_REGISTRATION.md](C1_REGISTRATION.md), section 5). From now on, a file below changes only for a crash or a failed
harness check, and every change is recorded with its reason in the results.

## Files (SHA-256)

| File | SHA-256 |
|---|---|
| `experiments/track_c/c1.py` | `86ad2713829db2cf58a62910a1f7214080c671b02712eb32ad8a49a13bf9feb5` |
| `experiments/track_c/c1_analysis.py` | `c926d485a2c4e6597d4a69bec36fa71f24e30b0acf565b31e6323b81a201d796` |
| `tests/test_c1.py` | `f9e0d8a26eb275d9d6441408852a4e0e64b1c79c6681756eeb3908aea79aca98` |
| `experiments/personalization/campaign3/patching.py` (WS2, used unchanged) | `8573023329ef26fb2f4ab49713597ad4e14929d36c0336cc73fbd21ffe3c02a1` |
| `experiments/personalization/weight_edit.py` (frozen editor, used unchanged) | `8ef13bc3c34efb869d3973d201e908df15a30887f1d1a4d547b09641364a95c0` |
| `experiments/personalization/facts.py` (prefixes) | `4a5a0a249716c45a0e52dbc3a50be377f0185f04d48584461489d5b0d510c235` |
| `neuralsurgeon/store.py` (strict JSON, tensor digest) | `1d36e2e6e3bc1985ed6101485df7860539e9a0cca95ed5fcc99ee639d0526c6b` |
| `benchmarks/.../2026-12-17-campaign3/data/facts.json` | `ec78103e83c13c101db9b624813337725be4de23a3c558b77294229f397dc7af` |
| `benchmarks/.../2026-12-17-campaign3/ws2/patching.json` (for the harness check) | `f0f4b2810244e7b8873b20e2592228632a4a3992ba6d914bd0aeba381fa9836d` |

Tests: `tests/test_c1.py`, 11 passed. On tiny random Qwen2.5 and Qwen3.5 models they check:

- the basic facts of exact patching;
- that AtP equals exact patching site by site as the clean-corrupt difference shrinks. In float64 the gap is 0.12 %
  (Qwen2.5) and 0.37 % (Qwen3.5) at a step of 1e-4, and it grows tenfold with a tenfold step: what remains is
  curvature, not a gradient error;
- the model layouts and the judging rules.

## Adaptations made before the freeze

None changes a measure, a fact set or a pass mark.

1. **Editor key in float32.** The frozen editor works in float32 (`cinv` is float32), but its key comes back in the
   model's type. At 4B (bfloat16) `cinv @ k` would fail. `c1.Editor` subclasses it and returns the key as float32.
   At 0.5B and 1.5B (float32) this changes nothing. The frozen file is unchanged.
2. **Which MLP the editor edits.** `weight_edit.mlp_out` is pointed at run time at this model's `mlp.down_proj`
   (Qwen3.5 keeps its layers under `model.language_model`). The frozen file is unchanged.
3. **Smoke test.** It uses facts in no measured set: A on the first calibration fact, B on test fact 7 (the
   measured B uses facts 1–6, A starts at fact 11). It sweeps only the first and last layers and is not judged. It
   now saves A before B starts, so a cut-off smoke keeps A.
4. **Checkpoint and resume** after every fact, as registered ("a checkpoint per fact").

## Smoke tests (not judged)

- **0.5B** (`--smoke`, 1 thread): it ran end to end.
  - A: LD clean 16.98, corrupt −13.88, 36 tokens. AtP took 0.9 s; exact patching of 6 sites took 35.7 s.
  - B: the planted edit took (LD 11.24 against −5.34 before). The covariance took 146 s.
- **4B** (3 threads), with bfloat16, the linear-attention layers and the editor:
  - A ran through, but its result was lost: the script then saved only at the end.
  - B was cut off by my own 7,000 s `timeout`, during the edit. The covariance over 20,000 tokens took about 55
    minutes, measured by sampling the process.
  - The editor was then timed separately at 4B, with a stand-in covariance, timing only. Each of its 25 steps takes
    110 s (67 s forward over 12 rows, 43 s backward). The key takes 228 s and the inverse of the covariance about
    220 s, once. Flushing denormals made no difference. **One edit takes about 50 minutes.**
  - Applying and reverting a bfloat16 edit is exact (checked with the store's digest).
  - Kept: the 0.5B smoke `benchmarks/track_c/c1/smoke_0.5b.json`, the editor timing script
    `experiments/track_c/c1_edit_timing.py` and its output `benchmarks/track_c/c1/edit_timing_4b.log`.

## Time, against the registered limits

Per fact in A, exact patching is 3 × layers batched passes, each of T × T tokens. The registration estimated with
T = 30; the smoke prompt has T = 36.

| Size | Estimate now | Registered limit |
|---|---|---|
| 0.5B | about 3 h (harness check, B, 20 A facts) | 4 h |
| 1.5B | about 9 h | 11 h |
| 4B | about 13 h (B about 6 h: covariance 1 h, 6 edits × 50 min; A about 7 h) | **10 h** |

**4B will very likely reach its limit before its 10 A facts are done, and then it is void as registered.** The
registration's 4B estimate (about 7 h) did not count the editor's 12-row batch or the slow reference code of the
linear-attention layers on this CPU. The limit stays as registered; it is not changed on my own. Whether to raise it
before 4B starts (to 16 h, for example) is for the owner to decide. 4B runs last, and only if 1.5B does not stop the
study.

## Amendment, 2026-12-31: 4B limit raised to 16 h (owner's decision)

The owner chose to raise the 4B limit from 10 h to 16 h. The change was made on 2026-12-31 at about 09:15 UTC, while
1.5B was running and before 4B started; no 4B result had been seen. Only the 4B `limit_h` in `SIZES` changed
(10.0 → 16.0). Nothing else changed: the pass, stop and void rules, the facts, the analysis and the other sizes'
limits all stay as frozen. The 0.5B and 1.5B runs used the code before this change; the two versions differ only in
that one number, which those runs do not read.

| File | sha256 before | sha256 after |
|---|---|---|
| `experiments/track_c/c1.py` | `86ad2713829db2cf58a62910a1f7214080c671b02712eb32ad8a49a13bf9feb5` | `308d600fefed47b336fd01f7c03c6b967cd12d6d38bd45ce99a2161b9aa6b289` |

`tests/test_c1.py` still passes (11 tests) and ruff is clean. The results will report the 4B limit as amended.

## Deviation, 2026-12-31: 4B run 1 killed for lack of memory, restarted unchanged

The first 4B run (started 15:34 UTC by the chain after 1.5B) was killed by the kernel's out-of-memory killer at about
19:20 UTC, about 3 h 50 min in. The cause was mine: while it ran I started the C2-S test suite, which loads
Qwen2.5-0.5B, and the two together went over the container's memory limit. The run had not reached its first
checkpoint, so it left no output; no 4B result was seen. Its log is kept as `benchmarks/track_c/c1/4b.oom_killed_run1.log`.
The run was restarted at 19:23 UTC from the start, with the same frozen files and command (`c1.py 4b`, 3 threads),
and the 16 h limit counts from the restart. No file was changed. From here on, no test or job that loads a model is
run beside a C1 run.

## Deviation, 2027-01-01: 4B run 2 lost to a container restart, restarted unchanged

The second 4B run (started 19:23 UTC on 2026-12-31) stopped when the container was restarted, some time after
23:24 UTC and before 00:37 UTC on 2027-01-01, between 4 h and 5 h 14 min in. The restart was not asked for by me or
by the run. It had not reached its first checkpoint: the checkpoint is written only once all of part B is done. Its
log is kept as `benchmarks/track_c/c1/4b.container_restart_run2.log`. That log has one result line, for the first
B edit ("Northwind Supplies took=True"). No other 4B result was seen, and nothing was chosen on that line: the run
is restarted from the start with the same frozen files, the same seed and the same command (`c1.py 4b`, 3 threads).
The 16 h limit counts from this restart. No file was changed.

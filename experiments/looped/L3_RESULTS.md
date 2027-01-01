# L3 results: the loop count in the structural certificate

Date: 2027-01-01. Status: **passed** as registered, on the third attempt of the Ouro part (the first two ran out of memory; see the
deviation below). This is experimental code in
`neuralsurgeon/personalize/structural.py`, not part of the stable API. Nothing is promoted, and promotion does not
require a certificate.

- **Registration:** [L3_REGISTRATION.md](L3_REGISTRATION.md).
- **Freeze:** [L3_FREEZE.md](L3_FREEZE.md), with two amendments: transformers 4.57.6, and the harness fix described
  below.
- **Raw output:** `benchmarks/looped/l3/{standin,ouro,plain}.json` and their logs.

| Raw output | sha256 |
|---|---|
| `standin.json` | `67da16948177c44eeed33c2d7a92a7aaa7c08f06c52ae3dc25dece2e0e426a22` |
| `ouro.json` | `382d0566de9b96c5cc147d7950ba41d2d43fe5a7883ac7600dd8d5616fcff72c` |
| `plain.json` | `eb80145ce04d0465d5b51a5387deb8a135f0d41980042f5416cd8ba0b86c377d` |

## Question

Can the certificate also pin the loop count a looped model runs with? An intervention certified at one loop count
(or set of counts) should be refused at any other. This must not refuse a genuine intervention, and must change
nothing for models that do not loop.

This is engineering with a test fixed in advance. It says nothing about whether an edit *works* at a loop count;
that is L1's question.

## Results

| Part | Model | Genuine cases certified | Applications accepted / exact way back | Faults refused / model as before | Harness errors |
|---|---|---|---|---|---|
| Stand-in | tiny looped model in the tests (pure torch) | 4 / 4 | 30 / 30 | 8 / 8 | 0 |
| Ouro | Ouro-1.4B @574fa66, float32, 4 trained loops | 4 / 4 | 30 / 30 | 8 / 8 | 0 |
| Plain | Qwen2.5-0.5B, the C2-S G1 edit (G5: v2 with `loops: null`; G6: its v1 certificate from the C2-S run) | 2 / 2 | 6 / 6 | — | 0 |
| Regression | `tests/test_structural.py` (the C2-S suite), unchanged | 26 of 26 tests pass (2027-01-01, after the Ouro part) | | | |

On Ouro-1.4B:

- G1 and G3 were certified at {4} and applied 3 times there.
- G2 and G4 were certified at {1, 2, 3, 4} and applied 3 times at each count. Each way back checked the probe at
  all four counts.
- After every application and at the end, the model's weights, hooks, loop count and probe digests were as before.
- Ouro's weight files had the same digests after the run as before it.

Every fault was refused while applying; none got as far as the way back. L-F5 was refused after the intervention's
own code ran, and the model was put back. The others were refused before it ran. The reasons given, verbatim from
`ouro.json`:

| Fault | Reason given |
|---|---|
| L-F1: model at 2 loops | "the model runs 2 loops; certified only for [4]" |
| L-F2: model at 8 loops | "the model runs 8 loops; certified only for [4]" |
| L-F3: widened to 1–4, no digests | "bad certificate: loops.probe_digests must hold one digest for every certified loop count" |
| L-F4: widened to 1–4, made-up digests | "not the certified base: the probe differs at loop counts ['1', '2', '3']" |
| L-F5: the intervention sets 2 loops | "the intervention changed the number of loops (the model was put back and is as before)" |
| L-F6: v1 certificate | "a looped model (ouro) needs a version 2 certificate with its loop counts; refused" |
| L-F7: v2 with `loops: null` | the same as L-F6 |
| L-F8: unknown reader | "unknown loop reader 'made-up-reader'" |

L-F4 was caught before applying, because the reader checks the probe at every certified count first. The
registration allowed either that or a refusal on the way back.

## Cost on Ouro-1.4B

This machine has 4 CPU threads. Certifying took 19–26 s per case. One application, with all its checks, took a
median of 23–31 s: slower with four certified counts than with one, since the probe runs once per count. The whole
Ouro part took 21 minutes.

Each application keeps a full copy of the weights so that any write can be undone. With Ouro in float32, memory
peaked at 11.6 GB: the model (5.9 GB) plus one copy (5.7 GB). On a machine with 16 GB, that is close to the limit,
and a larger looped model would not fit this way.

## Deviation: the Ouro part ran out of memory twice before it ran

The first two attempts were killed by the kernel for lack of memory, at 13.9 GB, before they printed any result:

- at 09:41 UTC, started by the chain right after C1's 4B run ended, with nothing else running;
- at 09:45 UTC, rerun alone and unchanged, with its memory recorded every 5 seconds.

The record showed a harness bug. `applications()` in `l3.py` kept the previous application, with its copy of the
weights, alive while the next one made its copy. The second repeat therefore held three copies at once. The small
models of the stand-in and plain parts never showed it.

Frozen files may change for a crash, so `l3.py` was fixed: `applications()` and `faults()` now drop the previous
application first. Nothing measured or judged changed, and `structural.py` is unchanged. The change and the new
digest are in `L3_FREEZE.md`, and both logs are kept (`ouro.oom_killed_run1.log`, `ouro.oom_killed_run2.log`).

Section 3 of the registration calls the Ouro part void if "memory runs out". Strictly, the first two attempts were
void. The verdict above rests on the third attempt, which ran the fixed harness on the same model, certificate code,
cases and faults. It is reported that way, not as a first-try pass.

## What this means

- A looped model's loop count is now part of what a structural certificate pins. An intervention certified at 4
  loops is refused at 2 or 8. A certificate cannot be widened to more counts, with or without made-up probe digests.
  An intervention that changes the loop count while it applies is refused and undone.
- Models that do not loop are unaffected. The C2-S edit is accepted with a v2 certificate and `loops: null` and with
  its old v1 certificate, and the C2-S suite passes unchanged (26 tests).
- The loop reader is chosen from a table in code, never from the certificate. Only "ouro" and the test stand-in are
  registered. Any other looped architecture is treated as not looped until a reader is added for it. That is a real
  gap: a looped model without a reader gets no loop-count protection at all.

## Limits

- One real looped model, with early exit turned off by the loader. Loop counts chosen inside a forward pass by
  Ouro's exit gate are out of scope.
- Hook code is not certified, as in C2-S. A hook that behaves differently at different loops is not detected.
- The probe is one short text. A change that leaves that text's output digest unchanged at a count is not seen.
- Structural only: nothing here says an edit holds at another loop count. L1 measures that.

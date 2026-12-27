# NCC pilot: stopped before its question was answered

Run on 2026-12-27 as registered in [`PILOT_REGISTRATION.md`](PILOT_REGISTRATION.md). Files: [`benchmarks/capability_compilation/pilot/`](../../benchmarks/capability_compilation/pilot/).
Everything is invented. It says nothing about real customers (A19).

**The pilot does not say whether the tasks need a model, and nothing about compiling.** The token limit was used up before one program existed.

| | Criterion | Result |
|---|---|---|
| P1 | the messages are clear | **holds:** all 160 messages count, 40 in every business |
| P2 | the tasks need a model | not measured |
| P3 | they can be solved | not measured |
| P4 | the program runs | not measured |

## What happened

All 24 replies of the compiler (four businesses, with and without a model, first version and two corrections) were cut at 32,000 output tokens. All 32,000 were thinking each time. There is no line of a program.
Then the runner stopped at its limit, before `direct` had been asked anything. `reference` and `free` need no tokens but were not run either: on their own they decide no criterion, and their results should not be known
before somebody decides how to go on.

| Output tokens | |
|---|---:|
| authors, readers, programmers | 246,547 |
| compiler | 768,000 |
| **together** | **1,014,547** |

## Mistakes of the plan

1. **The limit for one reply was a guess.** It was taken over from smaller tasks and not tried with one call.
2. **The sum was never made.** 24 replies of 32,000 tokens are 768,000. With the first step that breaks the limit without anything going wrong.
3. **The limit was broken by 14,547 tokens.** The runner counted only calls that had ended, while several were running.
4. **A cut reply was asked for again, twice, with nearly the same text.** Nothing suggested that it would end differently. That cost 512,000 tokens.

After the cut replies the next step was started by mistake and stopped at once. It had noted "no function" for 80 messages of one business. These are no wrong answers. They lie in `stopped/` and are not counted.

## What can still be used

The four businesses, their messages and right answers. No compiler saw more than the registered examples, and no arm has answered a message. A second attempt with the same businesses is
possible if its changes are registered first. The agreement of 160 of 160 has the known weakness: author, programmers and reader are the same model.

## Proposal for a second attempt (not decided, not run)

Same businesses, messages, prompts, arms and criteria. Only this changes:

| | Before | Proposed |
|---|---|---|
| Limit for one reply of the compiler | 32,000 | 64,000, as for the authors, who needed 42,000 to 52,000 |
| First step | all eight programs at once | **one program. If it is cut, everything stops there** and the pilot has failed on its compiler, at a cost of at most 64,000 |
| After a cut reply | asked again, up to twice | not asked again; that program is "none" |
| Corrections | at most two | at most one |
| Counting | calls that have ended | a call starts only if its whole limit still fits |
| Limit | 1 million | at most 1.5 million more: eight programs with one correction (1,024,000) and `direct` (16 replies of at most 29,000) |

The 64,000 is again not tried; that is what the first step is for.

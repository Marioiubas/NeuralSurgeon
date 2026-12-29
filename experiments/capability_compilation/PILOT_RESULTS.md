# NCC pilot: failed on its compiler, its question is not answered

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

## Second attempt, the same day: ended at its first step

Registered in [`PILOT_SECOND.md`](PILOT_SECOND.md) and approved by the owner. The compiler got 64,000 tokens for the tool hire, twice as many as before. **The reply was cut again, all of it thinking, no program.** By the rule fixed
before the call the pilot ended there. 64,000 of the approved 1.5 million tokens were used; nothing else was run.

**The pilot has failed on its compiler.** P2, P3 and P4 stay "not measured". This is no answer to whether the tasks need a model.

What can be said, from 25 replies without one line of a program:

- One request for a whole program that reads three languages and applies all rules did not end within 32,000 or 64,000 tokens, at this prompt and this setting of effort. Whether 128,000 would be enough is not known.
- It is not the rules. The programmers wrote `fields → answer` for the same businesses in 4,700 to 5,900 tokens, thinking included, and all eight programs agreed on every message. What differs is that the compiler also has to
  read the messages. That it gets lost there is a guess: the thinking is not visible.
- This is a finding about one way to compile. It is not one about compiling.

**Not to be done:** raise the limit once more and hope. If the line goes on, the compiler has to work differently, for example in small steps with a result of its own each: the fields, the rules as a program, the reading.
That is a new design with its own registration, and it can use the same businesses, because still no arm has answered a message.

**Added on 2026-12-29:** that design is registered in [`STEPS_REGISTRATION.md`](STEPS_REGISTRATION.md). Nothing above was changed. It failed too, and the line ended: [`STEPS_RESULTS.md`](STEPS_RESULTS.md).

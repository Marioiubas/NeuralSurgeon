# BL-1: by AI review, no model customer is good enough

Run once on 2026-12-22 with the code frozen at `d9edce3`, seed 102, 120 conversations for each of
three models. Registration, development record and amendment A1:
[`BL1_REGISTRATION.md`](../../../experiments/business_lab/BL1_REGISTRATION.md). Raw outputs and
sheets: [`benchmarks/business_lab/bl1/`](../../../benchmarks/business_lab/bl1/).

**Read by AI sessions, `qwen4b` misses the bar in all three languages:** 34, 33 and 33 of 40
conversations pass, and 38 are needed. The other two models were not read. No person has judged any
conversation, so every human verdict is still `null`. Everything below is synthetic and says nothing
about real customers.

## AI review (amendment A2)

The owner accepted an independent AI session in place of a person on 2026-12-23. The rules were
committed before anyone judged a test conversation (`508fb5e`), and the answers before they were
scored (`25b6347`). Three separate sessions each opened only the file of their language.

| `qwen4b` | English | German | Greek |
|---|---|---|---|
| planted mistakes noticed (7 of 8 needed) | 8 of 8 | 8 of 8 | 8 of 8 |
| right language | 40 of 40 | 40 of 40 | 38 of 40 |
| keeps the goal | 34 of 40 | 33 of 40 | 35 of 40 |
| **both (38 needed)** | **34 of 40: missed** | **33 of 40: missed** | **33 of 40: missed** |
| Wilson 95% for both | 0.71 to 0.93 | 0.68 to 0.91 | 0.68 to 0.91 |
| natural, 1 to 5, a model's opinion | 3.6 | 2.9 | 3.0 |

What went wrong in the 20 failed conversations, from the reviewers' notes:

- **The last turn is the weak spot:** 9 of 20 have a fault there. After the shop's "Is there anything
  else?" the customer answers as the shop ("Is there anything else I can assist you with today?"),
  changes the wish, or takes it back.
- Invented events: a delivery that never came, bottles that were already sent back.
- Wrong numbers: five instead of four, three left instead of two.
- Greek only: a single English word in the text ("packing slip", "additional") in two conversations.

**How firm is this?** The reviewers called 6 of the 20 unclear (1 English, 2 German, 3 Greek). If all
of these had passed, the counts would be 35, 35 and 36: still missed. Greek would just reach 38 if
its two single English words were excused as well. English and German would not reach it.

**What it does not show.** The planted mistakes were plain ones, so catching them shows attention, not
the judgement of a person. Whether the reviewers are too strict was not measured. They are language
models, as is the author of the prompt. Files:
[`ai_review/`](../../../benchmarks/business_lab/bl1/ai_review/).

## Human verdicts

Criterion: right language and goal kept in at least 38 of 40 conversations.

| Model | English | German | Greek |
|---|---|---|---|
| `qwen4b` (Qwen3.5-4B) | `null`: not reviewed | `null`: not reviewed | `null`: not reviewed |
| `qwen` (Qwen2.5-1.5B) | `null`: not reviewed | `null`: not reviewed | `null`: not reviewed |
| `euro` (EuroLLM-1.7B) | `null`: not reviewed | `null`: not reviewed | `null`: not reviewed |

## Automatic hints: no verdict

Conversations, of 40, in which at least one hint fired:

| Model | English | German | Greek |
|---|---|---|---|
| `qwen4b` | 3 | 0 | 0 |
| `qwen` | 18 | 20 | 40 |
| `euro` | 40 | 40 | 40 |

Conversations, of 120, by hint. One conversation can have several.

| Hint | `qwen4b` | `qwen` | `euro` |
|---|---|---|---|
| a turn was cut off at 120 tokens | 0 | 48 | 109 |
| copies a sentence of the shop | 0 | 5 | 63 |
| repeats a whole message | 0 | 33 | 48 |
| words of the instructions | 0 | 0 | 23 |
| words of a shop employee | 3 | 9 | 16 |
| wrong language | 0 | 3 | 7 |
| unclear language | 0 | 0 | 2 |
| wrong or unknown order number | 0 | 6 | 4 |
| a number that is not on the card | 0 | 2 | 8 |

How to read this:

- A hint is not a failure, and **no hint is not a pass**. In development the hints missed invented
  facts and nonsense. They say nothing about whether the Greek is good Greek.
- Being cut off is a property of the 120-token limit together with the model. All 40 Greek
  conversations of `qwen` have it.
- The hints agree with what development suggested: `euro` and `qwen` have trouble, `qwen4b` much
  less.
- Compared with the AI review of `qwen4b`: all 3 conversations with a hint failed, and 17 without a
  hint failed too. The hints miss most problems.

## Time and tokens

Seconds are those of a batch of 8 divided by 8, on 4 CPU threads.

| Model | Seconds per turn | New tokens | Prompt tokens | Seconds per conversation |
|---|---|---|---|---|
| `qwen4b` | 10.2 (Greek 12.9) | 55 | 341 | 41 |
| `qwen` | 3.8 (Greek 4.6) | 79 | 406 | 15 |
| `euro` | 4.7 (Greek 5.0) | 99 | 413 | 19 |

A conversation has four customer turns because the scripted employee fixes that number. BL-1
therefore cannot say how many turns a free conversation with a model employee needs. The plan in
[`PROTOCOL.md`](PROTOCOL.md) §7 now counts 4 instead of 3 and uses these times.

## Checks on the files

- The three models got the same 120 episodes in the same order, from the same code and seed.
- All 1,440 customer turns are identical in the conversation, the turn record and the event log.
- The raw outputs were committed before anyone looked at them.

## Disclosures

- While checking the file format, after that commit, one English conversation of `qwen4b` was
  printed and seen by the author. The others were not read. Nothing about the models, the prompt or
  the criterion changed afterwards.
- Added after the run: the script that makes these counts, and Excel versions of the sheets. They
  contain the same rows as the CSV files. Neither touches an output.

## Limits

- 40 conversations per language: even 40 of 40 leaves a lower 95% bound of 0.91.
- One seed, one company, one scripted employee with fixed questions. A model employee will ask other
  things.
- `qwen4b` is from the same family as the employees. If only it passes, the lab has no customer of
  another family, and whether rankings depend on the customer model stays open.
- `qwen4b` was added after the other two looked poor in development, and chosen from 12 development
  conversations.

- **A fault in the customer's instructions.** A customer who bought 1 but is meant to ask for 2 is told
  only "it". This concerns 8 of the 120 episodes. Customers were judged against what they were told,
  so the result above stands, but it must be fixed before BL-2.

## Next

The roadmap foresaw this case: these models cannot play customers here, the bar is not lowered, and
the prompt is not tuned on seed 102. BL-2, which needs believable customers, does not start. The
owner decides between:

1. **B3 with scripted customers.** The employee, its tools and permissions can be built and tested
   without a language model as customer. Nothing may then be said about language.
2. **A stronger customer**, as a new registered study on a fresh seed: a larger open model, or a paid
   one (decision D5). Ending the conversation before the weak last turn would be part of it. That idea
   comes from the test data, so only a fresh seed can test it.

**Decided on 2026-12-23: option 1** ([B3 registration](../../../experiments/business_lab/B3_REGISTRATION.md)).
Option 2 stays open.

People can still read the sheets at any time. Their verdict would replace the AI review.

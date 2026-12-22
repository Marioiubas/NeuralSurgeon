# BL-1: the conversations are recorded, the verdict is open

Run once on 2026-12-22 with the code frozen at `d9edce3`, seed 102, 120 conversations for each of
three models. Registration, development record and amendment A1:
[`BL1_REGISTRATION.md`](../../../experiments/business_lab/BL1_REGISTRATION.md). Raw outputs and
sheets: [`benchmarks/business_lab/bl1/`](../../../benchmarks/business_lab/bl1/).

**Whether any of these models can play a customer is not known yet.** Only people who read the
language can decide it, and nobody has. Everything below is synthetic and says nothing about real
customers.

## Verdicts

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
  less. How well hints predict people's answers is computed when the sheets return.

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

## Next

One fluent reader per language for packet 1 (`qwen4b`, 40 conversations each). Packet 2 (`euro` and
`qwen`, 80 each) is optional: models that nobody reads stay `null` and are not used. Under the roadmap B3
starts once BL-1 has met its criterion in at least one language.

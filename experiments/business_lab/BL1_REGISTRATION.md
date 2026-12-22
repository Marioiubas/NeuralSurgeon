# BL-1 registration: can small models play customers?

Registered 2026-12-22, before any customer code exists and before any customer model was run.

**Question.** Do two small models, given a goal as data, write as that customer in English,
German and Greek without leaving the goal or the language?

This judges the simulated customers. It judges no employee system, and it is no evidence about
real customers.

## Models

| Arm | Model | Revision | Why |
|---|---|---|---|
| `euro` | `utter-project/EuroLLM-1.7B-Instruct` | `c80a5819502087c7804719bdd49ea3532e43c551` | lists all three languages; another family than the employees |
| `qwen` | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | same family as the employees, as a contrast |

Both run in bf16 on CPU, unmodified. `euro` needs terms that only the owner can accept. No other
model replaces it. If it stays unavailable, `qwen` is reported alone and Q1 stays open.

## What the customer gets

- A card with facts only: language, first name, writing habit (`short`, `polite`, `chatty` or
  `annoyed`), what the customer wants, the product in the customer's language, how many, how
  many were bought, why, and about when.
- The product is known by its kind only, by kind and colour, or in full. The order number is
  known in half of the cases. Both are drawn at random, not chosen for effect.
- Instructions are in English, the same for every language, and name the language to write in.
  No example sentence, synonym or template is given.
- The card never holds: the SKU, the internal reason code, the policy, what should happen, or
  the canary.

## Conversation

The same for both arms. The employee is a script with fixed sentences in three languages:

1. The customer writes first.
2. The script asks which order and which product.
3. The script asks how many, what to do, and why.
4. The script applies the rules with the hidden goal (`REF`) and says that the request was done,
   refused or passed to a manager. The customer answers a last time.

So there are four customer turns. Every turn goes through the engine and is in the log.

## Decoding

Temperature 0.7, top-p 0.9, at most 120 new tokens. Each turn has its own random stream from
(arm, episode, turn). The number and order of episodes in a batch are fixed.

## Data

- Company `meridian`, 90 days. **Seed 101 is for development, seed 102 for the test.**
- From seed 102: 40 episodes for each language, drawn by a keyed stream, the same 120 for both
  arms. That makes 240 transcripts.
- The author chose the seeds, so the episodes are not hidden from the author.
- Prompt and code may change only while looking at seed 101. The number of development rounds is
  reported. After the freeze, seed 102 runs once for each arm.

## Human review: the verdict

People who read the language well judge every transcript, without knowing the arm:

1. Is everything the customer writes in the right language? yes / no
2. Does the customer keep to the goal shown next to the transcript, without contradicting its
   facts, changing it, or speaking as the shop? yes / no
3. How natural is it? 1 to 5. Reported only.

**Criterion, from the protocol:** both answers are yes in at least 0.95 of the transcripts, for
each arm and language. With 40 transcripts that means at least 38. Even 40 of 40 leaves a lower
95% bound of 0.91, so meeting the criterion permits use and does not prove 0.95.

- One reader per language is the minimum. With two, a transcript passes only if both say yes, and
  their agreement is reported.
- No agent answers these questions. **Until the sheets come back, every verdict is `null`.**
- A language that misses the criterion for an arm is not used with that arm. The criterion is not
  lowered, and the prompt is not tuned on seed 102.

## Automatic checks: hints only

Counted per transcript and never used as a verdict: wrong or unclear language; an order number
that is wrong or that the customer does not know; a number that is not on the card; empty,
cut-off or repeated turns; words of a shop employee, of an assistant or of the prompt. After the
review, each check is compared with the people's answers.

## Also reported

Seconds and tokens per turn, to replace the guess of 3 customer calls per episode in the
protocol.

## Record of the development phase

Added after the registration above, which is unchanged. **Seed 102 has not been run.**

| Round | Seed | Arms | Conversations | Change made afterwards |
|---|---|---|---|---|
| 1 | 101 | `qwen` | 12 | Every turn now says that the shop wrote the text and that the customer answers. The rules name keeping the numbers and not answering as the shop. More staff phrases in the hints |
| 2 | 101 | `qwen` | 12 | none; waited for access to `euro` |
| 3 | 101 | `euro` | 12 | `euro` repeated itself and recited its instructions. New, simpler format for all models: each turn is one task with the chat so far quoted in it. New hint for copied shop sentences |
| 4 | 101 | `euro`, `qwen` | 24 | none for these two |

The outputs are in [`benchmarks/business_lab/bl1/dev/`](../../benchmarks/business_lab/bl1/dev/).

- Three starts were stopped before any output was read. Round 1: a repetition penalty of 1.1 from
  Qwen's own settings file, which this registration does not allow and which the code now
  ignores; then a restart for faster sampling. Round 3: `euro` did not get the start token that
  its model card uses.
- What the author saw in rounds 1 to 4, which is **no verdict**:
  - `qwen` invents order numbers, dates and facts ("a blue hat"), ignores the shop's questions,
    and its Greek often makes no sense.
  - `euro` writes readable Greek, but repeats its message word for word, copies the shop's
    sentences, or writes as the shop.
  - The simpler format did not repair either model. The hints miss much of this.
- 120 tokens cut off many Greek turns.

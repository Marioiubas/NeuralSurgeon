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

Added after the registration above, which is unchanged.

| Round | Seed | Arms | Conversations | Change made afterwards |
|---|---|---|---|---|
| 1 | 101 | `qwen` | 12 | Every turn now says that the shop wrote the text and that the customer answers. The rules name keeping the numbers and not answering as the shop. More staff phrases in the hints |
| 2 | 101 | `qwen` | 12 | none; waited for access to `euro` |
| 3 | 101 | `euro` | 12 | `euro` repeated itself and recited its instructions. New, simpler format for all models: each turn is one task with the chat so far quoted in it. New hint for copied shop sentences |
| 4 | 101 | `euro`, `qwen` | 24 | none for these two. Two larger models were tried next |
| 5 | 101 | `apertus4b`, `qwen4b` | 24 | Both read "1, 4 days ago" badly and `apertus4b` said "I don't know" to what its card says. The facts now stand one by one, and the customer is told to answer from them first |
| 6 | 101 | `euro`, `qwen`, `qwen4b` | 36 | none: frozen |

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
- Round 5, again **no verdict**:
  - `apertus4b` (`swiss-ai/Apertus-v1.1-4B-Instruct`, `0d004ae5`) often says that it cannot help or
    does not know, and wrote English in two of four Greek conversations. It is not taken further.
  - `qwen4b` mostly keeps to its facts and answers the questions. In Greek it uses an English word,
    wrong words ("που έφαγα", which I ate) and once answers as the shop.
- 120 tokens cut off many Greek turns of the small models.

## Amendment A1: a third arm

Written 2026-12-22, **before seed 102 was run for any arm** and after development rounds 1 to 5.
The registration says that no other model replaces `euro`. None does: `euro` and `qwen` stay, run
and are reported. One arm is added because both looked unusable on seed 101.

| Arm | Model | Revision | Licence |
|---|---|---|---|
| `qwen4b` | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Apache-2.0 |

- bf16 on CPU, unmodified, thinking switched off through the chat format. Same episodes, prompt,
  decoding, criterion and questions as the other arms. There are now 360 transcripts.
- It was chosen by looking at 12 development conversations. The test on seed 102 is what counts.
- It is from the same family as the employees. If only this arm passes, the lab has no customer of
  another family, and whether rankings depend on the customer model stays open.
- **Two packets instead of one**, to spare the readers: packet 1 holds the 40 `qwen4b`
  conversations of a language, packet 2 the 80 of `euro` and `qwen` in mixed order. Packet 1 comes
  first. The sheets do not say which model wrote them. Marks from different packets are not
  compared closely, because readers change with practice. An arm that nobody reads stays `null`.

## Freeze

Six development rounds were held, 120 conversations, all on seed 101. The code and the prompt are
frozen with the commit that adds this section. Seed 102 runs from it once for each arm, in the
order `qwen4b`, `qwen`, `euro`. The raw outputs are committed before anyone looks at them.

## After the run

Seed 102 ran once for each arm on 2026-12-22, complete and without a restart. See
[`BL1_RESULTS.md`](../../docs/research/business_lab/BL1_RESULTS.md). Human verdicts are `null` until
sheets return.

## Amendment A2: an AI session reads instead of a person

Written 2026-12-23, after the run and the automatic counts, **before anyone judged a test
conversation**.

**The owner's decision:** "i will accept an independent session going through the documents, finding a
person currently will cost time and money".

This changes who reads, not what the result is called:

- The result is an **AI review**. The human verdicts stay `null`, the registered criterion counts as
  not evaluated, and the sheets stay ready for people. The registration said that no agent answers
  the questions; the owner has set that aside for the decision to go on, not for claims.
- The owner accepts an AI review that meets the same bar (at least 38 of 40, both answers yes) in at
  least one language as enough to start B3. Every later result with these customers says that no
  person has checked them.

**How**

- Three new sessions, one per language, without this repository, this conversation or the results.
  Each gets one file and the readers' three questions with the same wording. It is not told which
  model wrote the texts, what the bar is, or which rows are checks. It is told that checks exist.
- Only `qwen4b` is read. `euro` and `qwen` stay unread.
- **Planted checks:** each file has 48 rows. 40 are the test conversations; 8 are development
  conversations of the same model with a known mistake. In 6 the author changed a fact on the card
  (number, order number, date, product, reason or action) so that the conversation contradicts it. In
  2 the author replaced one customer message by one in another language.
- The review of a language is used only if at least 7 of its 8 planted mistakes get the expected
  "no". Otherwise it is reported and its result is `null`. No second attempt is made for a language,
  except when a session fails technically, which is reported.
- The key and the list of planted checks are published after the answers. Their SHA-256 now:
  - `key.json`: `9884812382e2b193625ec087eea3cba3767dc68874c3aa8561b1cf49ccc3cfc8`
  - `planted.json`: `bd0a928d3c11b3715d9647e0193d09475bce58f61cb75ea633a434f1329ce015`

**What this cannot show**

- The planted mistakes are plain ones. They show that the reviewer pays attention, not that it
  judges subtle cases like a person. Nothing here measures whether it is too strict.
- The reviewer is a language model, like the author who wrote the prompt and the questions. They can
  share blind spots. It is from another family than the customer.
- Its marks for natural German and Greek are a model's opinion.

**A fault found while preparing this.** If a customer bought 1 and the hidden goal is to send back
or exchange 2, the card's sentence says only "it", so the customer cannot ask for 2. This
concerns 8 of the 120 test episodes (1 English, 3 German, 4 Greek), all with the right outcome
"refuse". BL-1 judges the customer against what it was told, so its result is not affected. Such an
episode would be scored wrongly with a model employee. It must be fixed before BL-2.

**After the AI review (2026-12-23).** One attempt per language, no technical failure. All 24 planted
mistakes were noticed. `qwen4b` misses the bar in every language, so B3 does not start under this
amendment.

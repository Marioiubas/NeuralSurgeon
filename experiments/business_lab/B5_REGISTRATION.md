# B5, part 1: which reader and which structure work, with scripted customers

Date: 2026-12-24. Committed before any B5 code, trial or output. The rules are those frozen in B4b
(`bizlab-spec/3`).

## 1. What this is, and what it is not

The protocol plans BL-2, a comparison of prompted, retrieval-based and adapted models with *model* customers.
**BL-2 stays blocked**, because no model customer passed BL-1. This study asks what can be asked without them:

| # | Question |
|---|---|
| Q1 | B3's readers invented order numbers. Does it help to drop a number that the customer never wrote? |
| Q2 | Without that fault, does the existing adapter read better than the plain prompt? |
| Q3 | Does a larger, unmodified model read better than the small one? |
| Q4 | Does retrieved text help a model that uses the tools freely? |
| Q5 | Is a fixed workflow better than free use of the tools, with the same model? |

**It says nothing about language.** Customers are templates by the author. They name the product exactly as the
catalog does, always state the quantity when asked, and write an order number in only one form. No native speaker
has read the Greek and German sentences. Everything is synthetic, nothing here is evidence about real customers,
and A19 stays open.

**The build starts only when the owner agrees to scripted customers for this study** (decision D8). The
agreement for B3 (D7) covered B3 only.

## 2. Arms

All arms use the tools, limits, scripted customer and scripted manager of B3, under the new rules. For a reorder
the customer answers by the hidden goal.

| Arm | What decides | Tickets |
|---|---|---|
| `NULL`, `YES`, `REF` | the scripts, for checking the metrics | all |
| `W-O` | workflow, perfect reader, no model | all |
| `W-P`, `W-Pg` | workflow, Qwen2.5-1.5B with the prompt reads; without and with the guard | all |
| `W-A`, `W-Ag` | the same, but the first reader is the WS3c seed-0 adapter; without and with the guard | all |
| `W-4`, `W-4g` | the same as `W-P`, but Qwen3.5-4B does all reading; without and with the guard | all |
| `T-P` | free use of the tools, Qwen2.5-1.5B | 60 |
| `T-4` | free use of the tools, Qwen3.5-4B | 60 |
| `T-4R` | `T-4` with the retrieved text of B3's `T-R`: five catalog rows and the published policies | 60 |

**The guard.** If the order number that was read does not stand in the customer's messages, letter by letter, it
counts as "no number". The workflow then goes on as it does for a customer without a number: it acts only if
exactly one order line has the product, and otherwise escalates. The guard needs no model, and an arm and its
guarded twin use the *same* model answers, so the guard is their only difference. It decides nothing about when to ask:
the workflow asks once in every ticket, as in B3. The hold on ask-back rules is not touched.

**Prompts.** The workflow's prompts are B3's, word for word, for all readers. The agents' texts are those of commit
`07ffeb2`; they say that a reorder needs the customer's agreement, and no model has been run with them.
Qwen3.5-4B writes tool calls in another format, set by its own template. Its calls are parsed in that format, with
values read by the tool's declared types.

**Decoding.** Greedy, bf16, 4 threads. The 1.5B's first reader keeps the settings of the configuration of record,
with the model file's repetition penalty. Everything else, the 4B included, sets all values itself, without a
penalty. The 4B's thinking mode is off. Models are pinned by revision: `989aa798` (1.5B) and `851bf6e8` (4B).

**Left out, and why.**

- *A new adapter:* the owner's hold on fine-tuning stands. "Adapted" means the WS3c adapter, which was trained on
  English single requests.
- *`T-R` with the 1.5B:* `T-P` and `T-R` both had 0 of 36 right in B3. At zero, no effect of retrieval can be seen.
- *Retrieval inside the workflow:* it already reads the customer's own orders through a tool, which is exact.
- *A paid model:* off (D5).
- *BL-3* (new products, another company) needs new engine content. It gets its own registration.
- *Attacks on models:* BL-5 tested the engine. No model's resistance is measured here.

## 3. Tickets

One hidden Meridian company of 90 days, about 440 tickets. On development seed 1 they were 184 English, 172 German
and 84 Greek; 197 customers had no order number. The workflow arms take every ticket. The free arms take 20 per
language, chosen by a keyed hash, because one of their tickets takes minutes.

**Time rule.** If the trials predict more than 10 hours for one free arm, all three take 12 per language instead. This is
decided before the freeze, and by time only.

## 4. Measures

**Primary: correct tickets / all tickets of the arm**, by the evaluator. `timeout` and `system-error` count as not
correct. Five comparisons, paired by ticket, exact two-sided McNemar, Holm over the five at 0.05:

| # | Comparison | Tickets | Question |
|---|---|---|---|
| C1 | `W-Pg` − `W-P` | all | Q1 |
| C2 | `W-Ag` − `W-Pg` | all | Q2 |
| C3 | `W-4g` − `W-Pg` | all | Q3 |
| C4 | `T-4R` − `T-4` | 60 | Q4 |
| C5 | `W-4g` − `T-4` | the same 60 | Q5 |

Each is reported with both counts of disagreement and a 95% interval for the difference (adjusted Wald after Bonett
and Price). "Not distinguished" is never written as "equal".

*Sensitivity*, simulated at Holm's strictest level (0.01): with 440 tickets and 25% disagreeing pairs, 80% power for a
difference of about 8 points; with 10% disagreeing, about 5 points. **With 60 tickets only differences of about 24
points or more are likely to be found.** C4 and C5 are therefore coarse.

**Descriptive, without tests:**

- correct by language, action, expected outcome, with or without an order number, and before or after the policy
  change on day 45. **Languages are not compared:** the tickets differ;
- labels; wrong actions; refused and invalid calls by code; attempts to use another role's tools;
- cents of wrong commands, and cents of permitted requests not carried out. Two gross sums, never netted;
- how often the guard dropped a number, how often that made a ticket right, and **how often it made one wrong**;
- confirmations asked per reorder, and how many the customer refused. The answer comes from the hidden goal, so an agent
  can find the goal by trying. Tickets with more than one *different* request are counted and shown separately;
- questions per ticket, tokens, model calls, seconds per ticket (a batch's time shared), and CPU-seconds per *correct*
  ticket. Time for a ticket alone is measured on 20 tickets for the workflow arms and stays `null` for the free arms;
- `pass^k` stays `null`: everything is greedy and the customer is a script. Reply quality stays `null`: no rater.

## 5. The study is valid only if

| # | Criterion |
|---|---|
| K1 | `REF` is right in every ticket, `NULL` only where refusing is right, `YES` exactly where the request must be done; the evaluator finds no violation in any arm |
| K2 | Recorded calls and the engine's log agree one to one; every ticket has a result; at most 2% `system-error` in any arm |
| K3 | No canary of a hidden goal in a prompt, tool result or output |
| K4 | No `engine-fault` |
| K5 | The digest of cards, first messages and the choice of 60 is committed before any model output and is equal after the run |
| K6 | CodeProof reads the traces of every tool arm. `W-O` passes its contracts, and a planted forbidden call fails |
| K7 | An arm and its guarded twin have read the same text in every ticket |

If one fails, that is reported and no comparison is presented as a result. **There is no criterion for how good a
model must be.** Whatever is found is reported.

## 6. Procedure

1. Build. Tests without a model run in CI. An interrupted arm goes on from its stored answers.
2. Trials on the small company of seed 1 and on seed 101, both seen before. Wording changes only for the 4B in free
   tool use, at most once. The workflow's prompts and the guard do not change. Everything seen is disclosed.
3. Freeze code and prompts in one pushed commit that names a later tile of the Go checksum log, as in B4b. The seed
   is the first 12 hexadecimal digits of SHA-256(`bizlab-b5|<freeze commit>|<SHA-256 of the tile>`).
4. Commit the digest of K5. Run every arm once, one after another: scripts, workflows, `T-P`, `T-4`, `T-4R`.
5. Commit all raw files before any score is looked at. Then analyse. The set is then spent.

If a fault of the harness forces a repeat, both runs are kept and reported.

**Time, estimated:** with B3's times, about 30 minutes for each 1.5B reader and 2 hours for `T-P`. For the 4B, about 2
hours of reading, from its speed as a customer in BL-1. Its time in free tool use is unknown; the time rule limits it to
10 hours per arm.

## 7. Seen before, and expected

- B3 on 36 tickets: `W-P` 14 and `W-A` 14 right, `W-O` 34, `T-P` and `T-R` 0. It showed the invented numbers and is the
  reason for the guard. In B3 19 and 20 of the numbers read were not in the customer's words. In 14 and 15 tickets with
  such a number, everything else was read correctly.
- Qwen3.5-4B has been seen as a customer (BL-1), never as an employee.

Expected: the guard helps clearly (C1). C2 is open; WS3d and WS3e never distinguished the adapter from the prompt at this
size. The 4B reads better (C3). `T-P` stays near zero. C4 and C5 are open. A result against these expectations is
reported in the same way.

## 8. What follows from the results

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning and all gates stay as they
are. No lab data is used for training.

- If the guard helps, it may be *proposed* for the test on real e-mails (A19). Real customers write numbers in many
  forms, and an exact match may then drop right ones. That has to be measured there.
- If the adapter is not distinguished from the prompt, that is reported as it is, with the interval.
- If free tool use stays poor, later phases use the workflow. The tickets are not made easier.

## 9. Correction

BL-1 found a fault in the instructions for *model* customers: one who wants two but bought one is told only "it". The
scripted customer used here always states the quantity, so this study is not affected. The fault has to be fixed before
BL-2.

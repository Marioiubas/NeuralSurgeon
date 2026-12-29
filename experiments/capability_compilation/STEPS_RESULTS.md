# NCC pilot in small steps: failed in practice, the line ends

Run on 2026-12-29 as registered in [`STEPS_REGISTRATION.md`](STEPS_REGISTRATION.md). Files: [`benchmarks/capability_compilation/steps/`](../../benchmarks/capability_compilation/steps/).
Everything is invented. It says nothing about real customers (A19).

**This model could not compile these tasks, neither in one piece nor in steps, within these limits.** That is the sentence registered for this case. The rules became a program at once; the reading of the messages did not.
**Whether the tasks need a language model stays unanswered.** No arm has ever answered a message.

| | Criterion | Result |
|---|---|---|
| Practice | both programs complete for the tool hire | **missed**, in both rounds |
| S1 | complete in at least 3 of 4 businesses | **missed:** 0; the other three were not started, as registered |
| S3 | at most 10% of the compiler's calls cut | **missed:** 21 of 30 cut |
| S2, P2, P3, P4 | frame right, needs a model, solvable, runs | not measured |

Two programs without shared code counted the same.

## What happened, on one business

| Step | Calls | Cut | Tokens | Result |
|---|---:|---:|---:|---|
| 1 fields | 1 | 0 | 4,384 | 9 fields, good format at the first try |
| 2 rules program | 1 | 0 | 5,611 | **right on all 8 examples at once**, from the values it had filled in itself in step 1 |
| 3 plans | 4 | 0 | 6,540 | all usable, 4 parts each |
| 4 reading parts, first | 16 | **14** | 188,761 | 2 parts |
| 4b corrections | 8 | **7** | 94,257 | 1 part |
| **All** | **30** | **21** | **299,553** | |

- Limit of a reading part: 12,000 tokens. Round 1 with effort `high`, round 2 with `medium`.
- **Without a model, no part ever came out:** 12 of 12 replies cut.
- With a model, 3 of 12 came out: what the person wants (once in each round), and two smaller fields (round 2). On the 8 examples they had 0 of 8, 2 of 8 and 1 of 16 values wrong. The parts for "which item, which hire" and for the days never came out.
- Used: 299,553 of the approved 1.5 million. The stop saved the rest.

## What can be learned

- **It failed in another way than the first design.** There every token went into thinking. Here the thinking ended, and the model was cut while writing: in the 21 cut replies, thinking took 4,192 to 11,629 tokens, the rest was text. The splitting did help the thinking to end. It was not enough.
- **Rules are cheap to turn into code, understanding language is not.** Fields and rules together took 9,995 tokens. For the reading, the plans asked for long lists of words, stems and jobs in three languages, or for 12 to 15 example messages in a prompt.
- For comparison, in the first pilot the same model *read* 48 messages into ready-made fields for 4,000 to 4,800 tokens. That says something about cost only; how right it was with these fields was not measured.

These are observations on one business and one model, not tested claims.

## What this does not show

- **Not that such tasks cannot be compiled.** The limit of 12,000 tokens for a part was my choice and a guess. The replies that did come out needed 9,283 to 11,478 tokens, so a larger limit might have been enough for some parts. That was not tried.
- **Not that the messages need a model.** Code that was cut off is not code that fails. This is why P2 is "not measured" and not "passed".
- Nothing about other models, other languages or other businesses.

## Was it the harness?

Checked after the replies were committed: each cut call was one single reply that ended at exactly 12,000 tokens, with the registered setting, no tools and the right model. No call failed technically. One weakness: the harness keeps no text of a cut reply, so nobody can see how far a part had got.

## What follows

As registered: **no third design, and no larger limit after the fact.** The four businesses are spent for this question. The study described in [`CAPABILITY_COMPILATION_WORKSTREAM.md`](../../docs/research/CAPABILITY_COMPILATION_WORKSTREAM.md) is not registered.
Nothing was promoted; the configuration of record, the 0.90 bar and A19 stay as they are. Only the owner can open the question again, as a new line with its own registration.

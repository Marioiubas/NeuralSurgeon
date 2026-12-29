# WSP-4: results

Date: 2026-12-27. Registration with its amendment: [`WSP4_REGISTRATION.md`](WSP4_REGISTRATION.md). **W4 and W5 are met. W1 (primary), W2, W3 and W6 are not met.** One run, 184 result files, no technical failure.

**In one paragraph:** 50 invented facts were written into Qwen2.5-0.5B-Instruct, 25 at a time, by a new method that solves for a few neurons instead of searching by gradient. On new wordings it was right in 54.5%, the older ROME in 49.5%. **That difference is not proven** (p = 0.19). A prompt that simply contains the facts reached 86%.
The new method also changed more than half of the answers about companies that had nothing to do with the facts. **As registered, the line of editing real models ends here.**

## Criteria

| # | Criterion | Result | |
|---|---|---|---|
| **W1** (primary) | right on more test wordings than ROME at 25 facts | 0.545 against 0.495; difference +0.05, interval −0.05 to +0.15; p = 0.19 | **not met** |
| W2 | at least 90% of general statements unchanged and perplexity at most +2%, in both sets | 92.5% and 92.5%; perplexity **+3.8%** (A) and +1.0% (B) | **not met** |
| W3 | at least 90% of answers about 12 other companies unchanged, in both sets | 46% and 46% | **not met** |
| W4 | controls at most 5% right | swapped answers 0%, random 0.5%, unedited 0.5% | met |
| W5 | exact way back | digest of the base again in both models; 118 of 118 edits changed only the listed neurons | met |
| W6 | at most 5 points behind retrieval | **31.5 points behind** (interval 21.5 to 41.5) | **not met** |

W1 not met is not proof that the two methods are equally good. It means that 50 facts did not show an advantage.

## All arms, small model

Shares; test wordings with 95% interval over facts.

| Arm | Facts | Main wording | Wordings used for construction | **Test wordings** | Other companies unchanged | General statements unchanged |
|---|---|---|---|---|---|---|
| **E-circuit** (new) | 25 | 0.94 | 0.96 | **0.545** (0.455–0.630) | 0.46 | 0.93 |
| E-rome | 25 | 0.74 | 0.75 | 0.495 (0.395–0.595) | 0.12 | 0.51 |
| E-memit | 25 | 0.62 | 0.54 | 0.390 (0.285–0.495) | 0.42 | 0.84 |
| **P-retrieval** | 25 | 1.00 | 0.90 | **0.860** (0.805–0.910) | 0.10 | 0.16 |
| P-oracle | 25 | 0.94 | 0.89 | 0.865 (0.800–0.925) | | |
| E-circuit | 1 | 1.00 | 1.00 | 0.645 (0.575–0.715) | | |
| E-rome | 1 | 1.00 | 0.98 | 0.695 (0.610–0.775) | | |
| E-circuit | 10 | 1.00 | 1.00 | 0.525 (0.375–0.663) | 0.67 | 0.96 |
| E-circuit | 50 | 0.88 | 0.95 | 0.520 (0.430–0.605) | 0.28 | 0.83 |
| unedited | | 0.00 | 0.01 | 0.005 | 1.00 | 1.00 |
| C-swap | 25 | 0.00 | 0.00 | 0.000 | 0.53 | 0.93 |
| C-random | 25 | 0.02 | 0.01 | 0.005 | 0.00 | 0.00 |

- **It learns wordings, not facts.** Nearly everything it was built from comes out right (0.96), but only half of the new wordings do.
- **With one fact ROME is not worse** (0.695 against 0.645, not a proven difference). The new method loses less when more facts are added: from 1 to 25 facts it goes from 0.645 to 0.545, ROME from 0.695 to 0.495.
- **It is better than MEMIT** on test wordings (+15.5 points, interval +5 to +26). This comparison was not a criterion.
- **It does less damage than ROME at 25 facts**, but it got 24 other companies as counterexamples and ROME cannot use any. This too was not a criterion, and the damage is still too large.
- **Other companies:** 75 of 600 answers about them began with one of the new facts. A wrong answer of this kind sounds as sure as a right one.
- **The prompt has the same weakness here.** The three best matching statements are always put in front, also for a company that is not in the list. The answers then change nearly always, and 88 of 600 began with somebody else's fact. In a prompt this can be prevented by leaving out statements that do not name the company; that was not tested here. Without a question about these facts nothing is in the prompt and the model is unchanged.
- **A written fact is not used.** Questions that need the fact to be applied (for instance the number of legs of the animal): 1 of 32 right, as many as without the edit. With the fact in the prompt it is 4 to 6 of 32, so the model is also too small for this. Digits and words are not treated as the same here, which makes all these figures strict.
- **Time:** solving for 25 facts takes 0.3 seconds, after the model has read 262,144 word pieces of text once. ROME needed 52 minutes and MEMIT 54 for the same 25 facts, two at a time on this machine. Speed is the clearest advantage, and it does not help if the result cannot be used.

## Middle model (1.5B, secondary, decides nothing)

| Arm | Facts | Main wording | Test wordings | Other companies unchanged | General statements unchanged |
|---|---|---|---|---|---|
| E-circuit | 25 | 0.94 | 0.310 (0.240–0.385) | 0.86 | 0.95 |
| E-circuit | 1 | 0.88 | 0.335 (0.265–0.405) | | |
| P-retrieval | 25 | 0.88 | 0.875 (0.815–0.930) | 0.19 | 0.20 |
| P-oracle | 25 | 1.00 | 0.910 (0.875–0.945) | | |

The larger model is disturbed less but takes up new wordings worse, and perplexity rose by 9.7% (A) and 4.2% (B). It gives **no sign that the method gets better with size**. Its constants came from a fallback (see the registration).

## The expectation was partly wrong

- **W1 was expected to be met and is not.** On practice facts new wordings were at 0.735, on the hidden ones at 0.545. The constants had been chosen on practice facts, and the hidden kinds of questions are different. The practice number was too good, as the registration had warned.
- W2 "narrowly met or not", W3 not, W6 not, W4 and W5 met, "use" questions fail: as expected.
- The amendment had set the limit of +2% perplexity on the validation text, where the small model was at +1.5% and the middle one at +0.3%. On the test text both went over it, the small one in one of two sets.

## What follows, as registered

- **W1 not met: the method is no shown progress over 2022, and the line of editing real models ends here.** No variant will be tuned on these facts.
- **W3 not met:** the method is not usable where one model serves more than one customer or topic.
- **W6 not met: retrieval stays the recommendation.**
- Nothing is promoted. The configuration of record, the 0.90 bar, "no fine-tuning", all gates and A19 (real e-mails) stay as they are.

**What was learned about mechanism:** what to write can be read from the weights alone. *When* to fire cannot; that needs the model to be run, and the state before the last layer tells companies apart too weakly. This comes from the practice tries and from W3, not from a test of its own.

**This says nothing about a language model as programmer.** None was asked here. Nor does it say that every way of editing must fail: one method, two sizes of one model family, 50 facts.

## How far this can be trusted

- **Order:** registration (`8e097a4`), programs frozen (`0138e67`), digests of the hidden facts (`479a9a2`), raw results before scoring (`1238b92`). All digests were unchanged after the run.
- **Two scorers**, written separately, give the same criteria and numbers ([`wsp4_recheck.json`](../../../benchmarks/weight_space/wsp4_recheck.json)). Both are by the same author.
- **Facts** by a separate AI session that saw only the format page. Not by a person.
- **ROME and MEMIT** are the unchanged code of Campaign III, with layers found best there, not tuned again. Other versions of them could do better. A stronger older method would only make the case against the new one stronger.
- **50 facts of five kinds** are not 50 independent kinds.
- **A fault in a table, without effect:** for arms with one fact, `by_set` in the score file shows only the last fact of each set. No criterion and no figure here uses it. The scorer was frozen and stays as it is.
- **Looked at after the run** ([`wsp4_after_run.json`](../../../benchmarks/weight_space/wsp4_after_run.json)), decides nothing: E-circuit is right on 78% of test wordings when the answer is one word piece and on 43% when it is longer. By kind: animals 0.83, countries 0.70, names of people 0.53, gifts 0.43, lengths of time 0.25. The count of new facts in answers about other companies for all arms except E-circuit is from here too.

## Files

[`benchmarks/weight_space/`](../../../benchmarks/weight_space): `wsp4_facts.json`, `wsp4_author.tar.xz` (the author's check and notes), `wsp4_constants_small.json`, `wsp4_constants_middle.json`, `wsp4_digests.json`, `wsp4_raw.tar.xz` (every answer), `wsp4_logs.tar.xz`, `wsp4_score.json`, `wsp4_recheck.json`, `wsp4_after_run.json`. Code: [`studies/wsp4/`](../../../experiments/weight_space/studies/wsp4).

```bash
mkdir -p /tmp/wsp4 && tar xJf benchmarks/weight_space/wsp4_raw.tar.xz -C /tmp/wsp4
```

```bash
python experiments/weight_space/studies/wsp4/wsp4_recheck.py benchmarks/weight_space/wsp4_facts.json /tmp/wsp4 benchmarks/weight_space/wsp4_score.json
```

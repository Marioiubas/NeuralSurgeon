# WSP-4: can facts be written into a real language model without a gradient search?

Date: 2026-12-26, written **before** the final code, the hidden facts and any result on them. The owner chose to go on to WSP-4 on this day, knowing that [WSP-3](WSP3_RESULTS.md) does not support it. This page gives the reason of its own that WSP-3 asked for.

**In short:** 50 invented facts, 25 at a time, in Qwen2.5-0.5B-Instruct. A new method writes a few new neurons, solved by least squares. It is compared with the older methods, with a prompt that simply contains the fact, and with controls that must fail. No language model is asked to program, nothing is trained, nothing is downloaded, no paid computer is used.

## What this is, and what it is not

- **It is an `analytical_editor`, not direct weight programming.** It sees activations of the prompts from which it is built and solves for known answers ([labels](../WEIGHT_SPACE_PROGRAMMING_WORKSTREAM.md#what-counts-as-wsp)). A trigger from the weights alone was looked for and **not found** (below). That is a negative result for the original idea.
- **The method was designed by an AI assistant** of the model family studied in WSP-1 to WSP-3, by trying on practice facts with full feedback. That says nothing about a model that reads weights.
- A model that repeats a fact need not be able to use it. This is measured separately.
- We found no earlier description of exactly this method. That is no claim that it is new. Closest: [ROME](https://arxiv.org/abs/2202.05262), [MEMIT](https://arxiv.org/abs/2210.07229) and [calibrated closed-form editing](https://arxiv.org/abs/2612.06650), which all search for what to write by gradient, at the name.

## What was tried before, on practice facts

Facts of earlier campaigns, seen many times. **These numbers were tuned on and prove nothing.**

| Try | Outcome |
|---|---|
| Output vector of the answer, added at the last word of the name (layers 0 to 16) | nothing: 0 of 20 at every strength |
| The same, pulled back through all attention heads (weights only) | nearly nothing: at most 2 of 20 |
| Output vector added at the **last word of the question**, layer 18 or later | 18 to 20 of 20. *What* to write can be read from the weights |
| Trigger from the weights alone (last word of the name) | does not separate companies. Running the name once through the model does |
| Trigger as an added matrix, layer 20 | fires, but has no threshold and disturbs other questions |
| Trigger as a new neuron, layers 20 and 22 | first word right, later words of an answer wrong: the layer after it reacts to the strong signal |
| **New neuron in the last layer** (23) | 12 facts, one at a time: 12 of 12, rephrased 31 of 36, new wording 17 of 24 |
| The same, 25 facts at once | 25 of 25, but only 27% of answers about other companies unchanged |
| With 4 more wordings and more counterexamples | 25 of 25, rephrased 0.83, new wording 0.76, general statements unchanged 0.93, **other companies unchanged 0.48** |

**Discarded:** the first figures on side effects compared with text that the model had generated with its built-in repetition penalty. The unedited model matched it in only 67%. All later figures compare with the unedited model under the same rules.

## The method

For each word piece of an answer, one of the least used neurons of the last layer is overwritten:

- **Trigger:** a direction that is +1 where this piece has to come and −1 elsewhere: ordinary text, the same questions about other companies, other questions about the same company, the other places of the same answer. Weighted least squares. A threshold is subtracted. The gate of the model (SiLU) keeps the neuron nearly silent below it.
- **Value:** the output vector of the piece, corrected for all other output words. Weights only.
- **Constants** (strength, threshold, weights of the groups) are chosen on practice facts by this rule: the best share on new wordings among settings that leave at least 90% of the general statements unchanged at 25 facts. Then frozen.

The base file is never written. An edit is a separate record with the digest of the base.

## Hidden facts

Made by a separate session that sees only a format page: 50 invented companies with one fact each, **five kinds of questions that differ from the practice kinds**, 10 facts each. For every kind: one main wording, 4 more for construction, 4 **test wordings** which no method sees. In addition 24 companies as counterexamples, 12 other companies for the test, 40 general statements, and for each fact, where possible, one question that can only be answered by *using* the fact. Two sets of 25 facts, A and B, each written into a fresh copy.

## Arms

| Arm | What |
|---|---|
| **E-circuit** | the new method, 25 facts at once; also 1, 10 and all 50 |
| E-rome | the earlier rank-one editor, layer 3, one fact after the other, 25; same construction wordings; also each fact alone |
| E-memit | the earlier batch editor, layers 3 to 5, 25 |
| P-retrieval | unchanged model; the 3 best matching of the 25 statements in front of the question, found by common words |
| P-oracle | unchanged model; the right statement in front of the question |
| C-swap | E-circuit with the answers exchanged between facts, judged by the true answer |
| C-random | E-circuit with random triggers of the same length |
| none | unchanged model |

E-circuit and P-retrieval also on Qwen2.5-1.5B-Instruct, with constants chosen in the same way on practice facts. That is secondary.

**Right** means: the whole answer, piece by piece, is the model's first choice each time. The same rule holds for all arms. **Unchanged** means: the same first choices as the unedited model along the four next pieces.

## Criteria

| # | Criterion |
|---|---|
| **W1** (primary) | *Holds many facts:* at 25 facts, E-circuit is right on more test wordings than E-rome. Unit: the fact (share of its 4 test wordings); 50 pairs; exact sign-flip test, one-sided, p < 0.05 |
| W2 | *General knowledge stays:* at 25 facts at least 90% of the general statements unchanged in both sets, and perplexity on ordinary text up by at most 2% |
| W3 | *Other companies stay:* at 25 facts at least 90% of the answers about the 12 other companies unchanged in both sets |
| W4 | *Not by accident:* C-swap, C-random and none each right on at most 5% of the test wordings |
| W5 | *Exact way back:* removing the edit gives the digest of the base; only the listed neurons differ |
| W6 | *Worth it against the simple way:* E-circuit at most 5 points behind P-retrieval on the test wordings |

Only W1 is primary. All others are reported with intervals (over facts, and over companies for W3).

**Expectation, written down now:** W1, W4 and W5 met. W2 narrowly met or not. **W3 not met. W6 not met.** Questions that need the fact to be *used* fail nearly always.

## Consequences

| Result | Then |
|---|---|
| W1 not met | the method is no progress over 2022 and the line of editing real models ends here |
| W3 not met | not usable where one model serves more than one customer or topic, whatever W1 says |
| W6 not met | retrieval stays the recommendation; the finding is about mechanism, not about use |
| all met | a larger study with a second author may be planned |

In no case is anything promoted. The configuration of record, the 0.90 bar, "no fine-tuning", all gates and A19 (real e-mails) stay as they are.

## Order

1. This page is committed.
2. Code, tests, format page; constants chosen on practice facts and written in an amendment; frozen.
3. The separate session writes the facts. Checked by counts only; digests committed.
4. One run, on this machine (4 cores), several hours, mostly for the older editors. Technical failures are repeated and kept.
5. Raw results committed, then scored, then recomputed by a second, separate scorer; then the report.

**A question for later, not part of this study:** whether a language model that is only given tools to look at the weights can write such a program itself. That would cost model calls and needs a separate yes.

## Amendment 1 (2026-12-26, before any hidden fact existed)

A full rehearsal on practice facts found a fault in the registered rule for the constants.

**The fault.** The rule looked only at general statements. With the constants it chose, 91% of them stayed as they were, but **perplexity on ordinary text nearly doubled** (+90% and +134% for the two sets). The triggers had been solved against only 8,192 words of text and fired by accident on text they had not seen. With 65,536 words the damage was +8%.

**Changes:**

1. Text for the triggers: 262,144 word pieces of the training part of wikitext, read once in half precision (averages only; the edited model stays in full precision).
2. The rule for the constants: best share on new wordings among settings that leave at least 90% of the general statements unchanged **and raise perplexity by at most 2%** on the validation part. The final test uses the test part.
3. The weights of ordinary text and of other companies (1 or 4 each) are part of the choice.
4. A general statement that turns up among the hidden ones is left out of the construction.

Criteria, arms and expectation stay as they are.

**Also tried, and it did not work:** 100 or 200 more invented companies as counterexamples. The share of unchanged answers about other companies hardly moved (0.34, 0.37, 0.39) and new wordings got worse (0.735, 0.69, 0.675). The state before the last layer seems to tell companies apart too weakly. W3 is therefore still expected to fail.

**Notes on the measures.** C-random destroys nearly all answers, also those to other questions. It shows that a right answer does not come from any large disturbance, and nothing finer. In C-swap each fact gets the word pieces of the next fact's answer, repeated or cut to its own length. ROME and MEMIT are the unchanged code of Campaign III with the layers found best there; they get the same eleven construction wordings, but not the counterexample companies, for which they have no use.

**Constants of the small model, chosen by this rule among 48 settings** ([all of them](../../../benchmarks/weight_space/wsp4_constants_small.json)): strength 80, threshold 0.1, weight of text 4, weight of other companies 1. On practice facts: main wording 0.90, new wordings 0.735, general statements unchanged 0.96, perplexity +1.5%, other companies unchanged 0.34. The middle model's constants come from the same frozen program and are added before anyone looks at the hidden facts.

**Frozen** with this amendment: all programs of the study and the format page ([digests](../../../benchmarks/weight_space/wsp4_digests.json)).

## Hidden facts exist (2026-12-26, before the run)

Written by a separate session that saw only the format page. Looked at by counts only: 50 facts in five kinds, 5 of each kind in each set; the author's check ran 59 rules, none failed; 32 facts have a question that needs the fact to be used; 127 word pieces in all answers together (1 to 5 each); every name is found in every wording; no name, wording or company in common with the practice facts; 2 of the 40 general statements also stood in the construction list and are left out there. [Digests](../../../benchmarks/weight_space/wsp4_digests.json) of all files of the author.

**Constants of the middle model** ([all 48 settings](../../../benchmarks/weight_space/wsp4_constants_middle.json)), added while the run of the small model was going and before any of its results was looked at: strength 80, threshold 0.3, weight of text 4, weight of other companies 4. On practice facts: main wording 1.00, new wordings 0.665, general statements unchanged 0.86, perplexity +0.3%, other companies unchanged 0.76.
**No setting of the middle model met the rule:** none left 90% of the general statements unchanged. The frozen program then takes the setting with the smallest rise in perplexity; this fallback was in the program but had not been written on this page. The middle model is a secondary arm and decides no criterion.

## Outcome

Run once on 2026-12-26/27: W4 and W5 met; W1, W2, W3 and W6 not met. See [`WSP4_RESULTS.md`](WSP4_RESULTS.md).

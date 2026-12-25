# BL-3b: is it the new products, or the example in the prompt?

**Registered 2026-12-25, before any code, prompt or output of this study.** The owner asked for the registration on
2026-12-25. Building and running it needs a separate yes (D10).

Synthetic simulation with scripted customers. Nothing here is evidence about real customers or satisfies A19.

## 1. The question

In [BL-3](../../docs/research/business_lab/BL3_RESULTS.md) the existing adapter fell from 316 to 265 of 440 tickets in a
new shop. In 61 of the 68 tickets that it lost, it had made up a product code instead of copying one from the rows it was shown. Most of the
made-up codes begin like `LAMP-RED-M`, the example in the prompt. That example has the form of the old shop's codes and
not of the new shop's (`4071-32`). BL-3 changed the products and left the example, so it cannot tell these apart:

- **Products:** the adapter handles unknown products and codes badly.
- **Example:** the adapter follows the example where it should copy.

**A fact found while planning, from the committed training data of WS2.** Every training prompt had an example in
exactly the form of that shop's codes: "like HOS-1234" for `HOS-4426`, "like BW-AB12" for `BW-RK29`. The training
prompts showed catalogue rows too. So in training it never mattered whether the adapter copied the row or
followed the example, and it never saw the two disagree. BL-3's new shop was the first such case. This makes the second
reading plausible. It does not show it.

## 2. What is changed

One thing: the example of a product code in the first reader's prompt.

| Version | The words in the prompt | Fits |
|---|---|---|
| `old` | `the catalog code of the product, like LAMP-RED-M` | `M` |
| `new` | `the catalog code of the product, like 6200-78` | `N` |
| `none` | `the catalog code of the product` | no shop |

`6200-78` has the form of the new shop's codes and cannot be one of them: no kind has the number 6200, and the last two digits
run from 1 to 5. The example of an order number, `O-000123`, stays in all versions. So do all other texts, the second reader's
prompt, the guard, decoding, tools, customer, rules, engine and evaluator. A test in CI shows that the versions
differ in these words only and that `old` is BL-3's text.

**The shops** are BL-3's `M` (Meridian) and `N` (Maserlund), twins ticket by ticket. `R` is not used.

## 3. Arms

| Arm | What decides | Shops | Versions |
|---|---|---|---|
| `NULL`, `YES`, `REF`, `W-O` | scripts, and the workflow with a perfect reader | `M`, `N` | – |
| `W-A`, `W-Ag` | workflow, WS3c seed-0 adapter reads first; without and with the guard | `M`, `N` | `old`, `new`, `none` |
| `W-P`, `W-Pg` | the same, Qwen2.5-1.5B with the prompt | `M`, `N` | `old`, `new`, `none` |

All tickets, about 440 per run. **Left out:** the 4B, because it lost nothing in BL-3 and takes 2.5 hours per run; the
free agent, because its prompt has no such example; new adapters, because the hold on fine-tuning stands.

## 4. Comparisons

Correct tickets by the evaluator, paired by ticket. Exact two-sided McNemar, Holm over the six at 0.05; 95% intervals
after Bonett and Price. All arms with the guard.

| # | Comparison | It asks |
|---|---|---|
| H1 | adapter, `old`: `N` − `M` | Is the fall there again? |
| H2 | adapter in `N`: `new` − `old` | Does a fitting example repair it? |
| H3 | adapter: `N` with `new` − `M` with `old` | What remains when the example fits in both shops? |
| H4 | adapter in `M`: `new` − `old` | Does a wrong example do harm in the old shop too? |
| H5 | adapter in `N`: `none` − `old` | Is no example better than a wrong one? |
| H6 | in `N` with `new`: adapter − prompt | Is the adapter still worse than the plain prompt? |

*Better* and *worse*: p after Holm below 0.05. *Held*: the interval's lower end is above −5 points, as in BL-3. "Not
distinguished" is never written as "equal".

**The answer in words, fixed now:**

| Finding | What is written |
|---|---|
| H1 is not *worse* | the fall did not repeat; nothing is said about its cause |
| H2 *better*, H3 *held* and not *worse* | the example explains the fall |
| H2 *better*, H3 *worse* and *held* | the example explains most of it; less than 5 points remain |
| H2 *better*, H3 *worse* and not *held* | both play a part |
| H2 not *better* and its upper end below +5, H3 *worse* | the example does not explain it; what is new in the shop does |
| anything else | open |

H4 is a check from the other side. If the example explains the fall, `new` should do harm in `M`. If it does not, that is
written next to the answer.

**Sensitivity**, simulated with 2,000 draws at Holm's strictest level, 440 pairs:

| Pairs that disagree | Shown as held if nothing changes | Difference of 5 points found | of 8 | of 11 |
|---|---|---|---|---|
| 10% | 90% | 74% | 100% | – |
| 20% | 64% | 35% | 85% | 99% |
| 30% | 48% | 21% | 64% | 94% |

In BL-3 19% of the adapter's pairs disagreed. A full repair (about 11 points) will be found. **"Held" in H3 may be missed even
if nothing remains**; then the answer is "open", and the interval says how much could remain.

**Descriptive, without tests:** the plain prompt in all versions and both shops; `none` in `M`; the arms without the
guard; misread fields; labels, wrong actions and the two sums of cents; groups by language, action and order number,
languages not compared; calls, tokens and seconds. And, now registered and not looked up afterwards: **how often the
code read is in none of the rows shown**, how many of those codes begin with `LAMP-`, how many have the form of four digits, a hyphen and two
digits, and how many are the example itself. The count is that of
[`after/product_codes.py`](../../benchmarks/business_lab/bl3/after/product_codes.py).

## 5. Valid only if

L1 to L5, L7 and L8 of BL-3 hold in `M` and `N`, and CodeProof reads the traces of every arm, passes `W-O` and fails a
planted forbidden call (L6). Two are added:

| # | Criterion |
|---|---|
| L9 | The prompts of two versions differ in the words of section 2 and nowhere else, checked on the recorded messages of every ticket |
| L10 | `old` is BL-3's text, by digest |

If one fails, that is reported and no comparison is presented as a result.

## 6. Procedure

1. Build: the runner takes a version of the example; a new analysis script. Tests without a model in CI.
2. Trials on the small company of seed 1 in `M` and `N`: at most six tickets per arm with a model, all tickets for the scripts and
   `W-O`. **They test the harness only.** `new` stays `6200-78` and nothing in a prompt changes afterwards. Everything
   seen is disclosed.
3. Freeze in one pushed commit that names a later tile of the Go checksum log. Seed = first 12 hexadecimal digits of
   SHA-256(`bizlab-bl3b|<freeze commit>|<SHA-256 of the tile>`). BL-3's seed joins the spent ones.
4. Commit the digests of cards, first messages and orders. Then run each arm once: scripts; then per reader, per version in the
   order `old`, `new`, `none`, `M` before `N`.
5. A second count from the event logs alone is written before any score is looked at. All raw files are committed before any score
   is looked at. Then analyse. The set is then spent.

If a fault of the harness forces a repeat, both runs are kept and reported. An interrupted run goes on from its stored
answers, and that is reported.

**Time**, from BL-3: about 15 minutes per reader, shop and version, so 12 runs in about 3 hours. No time rule is needed.

## 7. Seen before, and expected

Everything in BL-3's report was seen. In its trials two made-up codes had been noticed, and the example was
left as it was, as registered. No prompt with `6200-78` or without an example has been tried with any model.

Expected: the fall repeats (H1), a fitting example repairs most of it (H2), and `new` does harm in `M` (H4). H3, H5 and H6 are
open. With `new`, the adapter may make up codes of digits instead of letters; then they would be just as wrong and only look better. That
is why H2 counts right tickets and not the form of the codes.

## 8. What follows

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning, the hold on ask-back rules and all
gates stay as they are. No lab data is used for training.

- If the example explains the fall, the lesson is about use: **an adapter of this kind needs an example that fits the shop**, as in its
  training. BL-3's result stays as it is, with a note. It would not show that the adapter is better than the plain prompt;
  that is H6.
- If it does not, BL-3's warning about the adapter gets stronger.
- Either way this is one adapter (one seed), one example per version, two synthetic shops and scripted customers. Whether
  other examples act alike is not tested.

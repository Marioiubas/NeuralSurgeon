# BL-3b: the adapter's fall came from the example in the prompt

Run once on 2026-12-25 on hidden seed 8366864642958, with the code frozen at `da2a1de`. Registration:
[`BL3B_REGISTRATION.md`](../../../experiments/business_lab/BL3B_REGISTRATION.md). What was frozen, and all trials seen
before: [`BL3B_FREEZE.md`](../../../experiments/business_lab/BL3B_FREEZE.md). Files:
[`benchmarks/business_lab/bl3b/`](../../../benchmarks/business_lab/bl3b/).

In [BL-3](BL3_RESULTS.md) the adapter lost about 12 points in a new shop. The prompt's example of a product code had the
form of the old shop's codes, so BL-3 could not say whether the new products or the example was the cause. Here the same 440
tickets were played again in both shops, and only that example changed: `old` (`LAMP-RED-M`), `new` (`6200-78`, the
form of the new shop) or `none`.

**All ten validity criteria hold. The answer in the words fixed before the run: the example explains the fall.**

- **The fall is there again** with the old example: 347 → 281 of 440 tickets right.
- **A fitting example repairs it:** 281 → 367 in the new shop. That is not below the adapter's result in the old shop (347).
- **Leaving the example out does as much:** 281 → 369.
- **The check from the other side did not come out as expected.** The new shop's example did no measurable harm in the
  old shop, 347 → 344. So "a wrong example does harm" is not a general rule. One of the two mismatches did harm.
- **The adapter is still not ahead of the plain prompt**, 367 against 373 with the fitting example.

**This is synthetic operational evidence and a self-test by the authors of the code.** The customers are scripts and both
shops are invented. It is no evidence about real customers or real shops, and A19 (real e-mails) stays open. Nobody has
accepted the study independently, and nothing is promoted.

## The six comparisons

`M` is the old shop (Meridian), `N` the new one (Maserlund). All arms have the guard. Exact two-sided McNemar, Holm
over the six at 0.05; intervals are adjusted Wald. *Held*: the interval's lower end is above −5 points.

| # | Comparison | Right, of 440 | Only first / only second right | Difference in points, 95% interval | p after Holm | Words |
|---|---|---|---|---|---|---|
| H1 | adapter, `old`: `N` − `M` | 281 − 347 | 19 / 85 | −15.0 [−19.3, −10.6] | 2 × 10⁻¹⁰ | **worse** |
| H2 | adapter in `N`: `new` − `old` | 367 − 281 | 87 / 1 | +19.5 [+15.7, +23.3] | 3 × 10⁻²⁴ | **better** |
| H3 | adapter: `N` with `new` − `M` with `old` | 367 − 347 | 33 / 13 | +4.5 [+1.5, +7.6] | 0.014 | **better, held** |
| H4 | adapter in `M`: `new` − `old` | 344 − 347 | 7 / 10 | −0.7 [−2.6, +1.3] | 0.63 | not distinguished, **held** |
| H5 | adapter in `N`: `none` − `old` | 369 − 281 | 89 / 1 | +20.0 [+16.1, +23.7] | 9 × 10⁻²⁵ | **better** |
| H6 | in `N` with `new`: adapter − prompt | 367 − 373 | 3 / 9 | −1.4 [−3.0, +0.3] | 0.29 | not distinguished, **held** |

"Not distinguished" is not "equal". H2 *better* with H3 *held* and not *worse* is the row of the registered table
that reads "the example explains the fall".

**Against what was expected:** H1 and H2 came out as expected. H4 did not: harm was expected in `M` and none is seen.
H3, H5 and H6 had been called open.

## What can be said about the cause, and what cannot

Between two versions nothing differs but the words of the example, checked on the recorded messages of every ticket (L9).
The readers write greedily and the customers are scripts. So for this adapter, these two shops and these tickets, the example
is a cause of the loss, not only a companion of it. It does its harm where the codes are unlike it: in `M`, whose codes look like
`LAMP-RED-M`, the same words do none that can be seen.

**How it acts** can be seen from the codes. The reader is shown the matching rows of the catalogue and only has to copy a
code. How often its code was in none of those rows (registered as description):

| Reader | Shop | `old` | `new` | `none` |
|---|---|---|---|---|
| Adapter | `N` | **121** | 3 | 3 |
| Prompt | `N` | **59** | 1 | 4 |
| Adapter | `M` | 27 | 34 | 45 |
| Prompt | `M` | 26 | 32 | 43 |

- With `old` in `N`, 103 of the adapter's 121 begin with `LAMP-`, and 40 are `LAMP-RED-M` itself. In 53 cases only one row was
  there to copy from.
- With `new` the made-up codes did not turn into codes of digits: in `N` there are three. This had been the worry, and it is why
  H2 counts right tickets.
- With `new` in `M`, 13 of the adapter's 34 are `6200-78` itself. The wrong example is followed there too, but
  rarely, and it mostly takes the place of other made-up codes.

**Not shown:**

- **Why one mismatch does harm and the other does not.** `LAMP-RED-M` differs from `6200-78` in more than its form: it names a
  product, and it is made of parts that can be put together for other products. Codes of digits may also be easier to copy.
  The study does not separate these.
- **Whether other examples act alike.** There was one example per version.
- **Whether an example is ever needed.** `none` cost nothing measurable in `N`. In `M` it has the lowest counts, 342 against 347
  for the adapter and 344 against 350 for the prompt, and more made-up codes. This was not tested.

## The plain prompt suffers too, but less

Description, without tests; right of 440, with the guard:

| Reader | `M`: `old` | `new` | `none` | `N`: `old` | `new` | `none` |
|---|---|---|---|---|---|---|
| Prompt | 350 | 350 | 344 | **324** | 373 | 373 |
| Adapter | 347 | 344 | 342 | **281** | 367 | 369 |

**Looked up after the run, not registered**
([`after/repair.py`](../../../benchmarks/business_lab/bl3b/after/repair.py)):

- The plain prompt too is worse in `N` with the old example, −5.9 points [−9.8, −2.0]. BL-3 had left this open. The fitting
  example brings it +11.1 [+8.0, +14.2], against +19.5 for the adapter.
- So the ill-fitting example harms the base model, and the adapter makes it more prone to that: adapter − prompt is −9.8 points
  [−12.7, −6.8] in `N` with `old`, and between −0.5 and −1.4 in the five other places, where every interval includes zero.
- Of the 87 tickets that the adapter won back with `new`, 84 had a made-up code with `old`. For the prompt it is 45 of 51.
- With a fitting example both readers do better in `N` than in `M`. So `N` is not the harder shop. H3 alone could
  therefore hide a small remaining loss of the adapter; its distance to the plain prompt in `N` (H6) shows none that can be
  told apart.

## What each arm did

`W-O`, the workflow with a perfect reader, gets 426 in both shops. Without the guard:

| Arm | `M`: `old` | `new` | `none` | `N`: `old` | `new` | `none` |
|---|---|---|---|---|---|---|
| `W-P`, prompt | 217 | 216 | 214 | 197 | 209 | 210 |
| `W-A`, adapter | 190 | 188 | 188 | 180 | 199 | 200 |

**Without the guard most of the repair is hidden:** an invented order number stops the ticket before the product code matters.
The guard made 102 to 170 tickets right per run and one wrong in each.

What the tickets became, with the guard, in `N`:

| Arm | Needless escalations, `old` → `new` | Wrong actions | Wrong refusals | Cents of wrong commands | Cents of permitted requests not carried out |
|---|---|---|---|---|---|
| `W-Pg` | 104 → 49 | 8 → **11** | 4 → 7 | 43,391 → 47,451 | 767,121 → 418,248 |
| `W-Ag` | 148 → 54 | 8 → **15** | 3 → 4 | 55,971 → **95,966** | 1,061,954 → 484,183 |

**The repair has a price.** A made-up code is not found and goes to a person. Once the code is real, the ticket goes through, and
other misreadings take effect: the adapter's wrong actions rise from 8 to 15. The two sums of cents are never netted.

Fields read wrongly, of 440 (reason: of the returns and exchanges, about 330):

| Reader, shop | Product: `old` / `new` / `none` | Kind of request | Quantity | Reason |
|---|---|---|---|---|
| Prompt, `M` | 40 / 47 / 57 | 24 / 17 / 17 | 3 / 5 / 8 | 58 / 58 / 58 |
| Adapter, `M` | 41 / 47 / 58 | 33 / 20 / 17 | 3 / 5 / 6 | 58 / 57 / 57 |
| Prompt, `N` | **75** / 14 / 17 | 20 / 10 / 12 | 1 / 0 / 3 | 52 / 53 / 53 |
| Adapter, `N` | **133** / 15 / 17 | 35 / 26 / 25 | 1 / 0 / 2 | 52 / 52 / 52 |

Right by group in `N`, `old` → `new`. **Languages are not compared**, because the tickets differ.

| Arm | English, of 193 | German, of 176 | Greek, of 71 | Return, of 229 | Exchange, of 109 | Reorder, of 102 | Number known, of 208 | Not known, of 232 |
|---|---|---|---|---|---|---|---|---|
| `W-Pg` | 164 → 179 | 129 → 143 | 31 → 51 | 184 → 199 | 59 → 77 | 81 → 97 | 175 → 185 | 149 → 188 |
| `W-Ag` | 148 → 180 | 115 → 138 | 18 → 49 | 168 → 198 | 43 → 73 | 70 → 96 | 163 → 182 | 118 → 185 |

## Validity

| # | Criterion, shortened | Result |
|---|---|---|
| L1 | `REF` always right, `NULL` only where refusing is right, `YES` only where the request must be done | met: 440, 89, 305 of 440 in both shops |
| L2 | calls equal the engine's log, every ticket has a result, at most 2% `system-error` | met |
| L3 | no canary of a hidden goal seen, no `engine-fault` | met |
| L4 | `M` and `N` are twins; `W-O` differs on at most 1% | met: no difference at all |
| L5 | digests of cards, first messages and orders committed before any output, equal afterwards | met |
| L6 | CodeProof 1.0.0-rc.5 reads every arm; `W-O` passes; a planted forbidden call fails | met; all reading arms pass too |
| L7 | guarded twins read the same text | met |
| L8 | rules, engine and evaluator are those of BL-3 and B5; B5's tickets come out the same | met |
| L9 | the versions of the prompt differ in the words of the example and nowhere else | met on every ticket |
| L10 | `old` is BL-3's text | met |

A second count from the event logs alone (`recount/recount.py`), committed before any hidden score existed, agrees on every
ticket of all 32 runs, on all six comparisons and on the made-up codes. It is by the same author, so it guards against
slips and not against shared mistakes.

## Cost

12 reader runs in 4 hours 23 minutes, 767 to 775 model calls each except one with 761. The three versions cost about the same:
in `N` the adapter read 231,098, 233,295 and 228,688 prompt tokens and wrote about 28,000. A ticket took 2.3 to 3.3 seconds in
a batch. The time of a ticket alone, `pass^k` and the quality of replies were not measured and are `null`.

## Deviations and disclosures

- The run took longer than the 3 hours expected. It was not interrupted and no arm was repeated.
- Raw files of finished arms were pushed before the others had run. No score was looked at until all were committed
  (`7000710`). The arms therefore name different commits; the frozen folder is identical in all of them.
- `after/repair.py` and everything taken from it was written after the results were seen. It is marked above.
- Everything in BL-3's report was known when this study was planned. No data are pooled with BL-3.
- The trials are disclosed in the freeze note.

**Limits:** one adapter (one training seed), one small model, one example per version, two synthetic shops, scripted
customers who name products as the catalogue does.

## What follows

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning, the hold on ask-back rules and
all gates stay as they are. No lab data is used for training.

1. **BL-3's warning changes its object.** The adapter did not fail at new products as such. It followed an example that did not
   fit. BL-3's numbers stand; its report has a note.
2. **For prompts of this kind:** give an example in the form of the shop's own codes, or none. In the lab both worked in the new
   shop. That is a candidate for the test on real e-mails (A19), not a proven rule. WS2's own prompts always had a
   fitting example.
3. **There is still no reason from the lab to prefer the adapter.** It was ahead of the plain prompt in none of the six places, and it
   is the more fragile of the two when the prompt is wrong. That does not measure the configuration of record on its own
   task.
4. **For later evaluations:** a prompt written for one shop must be checked for traces of that shop before a new shop is
   played. Here such a trace alone cost the adapter 19.5 points in the new shop (H2).

This set is spent.

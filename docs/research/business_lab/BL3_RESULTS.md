# BL-3: in a new shop the 4B holds and the adapter falls behind

**Note of 2026-12-25.** [BL-3b](BL3B_RESULTS.md) repeated the adapter's part with other examples in the prompt. The fall is
there again, and an example that fits the new shop, or none, repairs it. Of the two readings
[below](#why-the-adapter-fell), the second is the one supported. The numbers here are unchanged.

Run once on 2026-12-24 and 25 on hidden seed 87762409507146, with the code frozen at `2378577`. Registration:
[`BL3_REGISTRATION.md`](../../../experiments/business_lab/BL3_REGISTRATION.md). What was frozen, and all trials seen
before: [`BL3_FREEZE.md`](../../../experiments/business_lab/BL3_FREEZE.md). Files:
[`benchmarks/business_lab/bl3/`](../../../benchmarks/business_lab/bl3/).

The same 440 tickets were played in two shops that differ only in names and codes: `M`, the known shop with clothes
and lamps, and `N`, a new one with small wooden things. A third shop, `R`, is the new one with other return rules.

**All eight validity criteria hold.** What was found:

- **The adapter got worse in the new shop:** 316 → 265 of 440 tickets right. There it is also worse than the
  same model with a plain prompt, 265 against 320.
- **Qwen3.5-4B in the fixed workflow held:** 410 → 421 of 440. A loss of 5 points or more is excluded by the interval.
- **The guard and the larger model help in the new shop too**, by 23 points each. These two findings of B5 are confirmed.
- **Open:** whether the 1.5B with the plain prompt lost anything, and whether the freely acting 4B did.
- The freely acting 4B followed the other rules in 47 of 51 tickets where the two sets of rules disagree. It never
  refused a request that only the new rules allow.

**The likely reason for the adapter's fall is that it makes up product codes**, mostly after the pattern of the example in
its prompt ([below](#why-the-adapter-fell)). This was looked up after the run and does not prove a cause.

**This is synthetic operational evidence and a self-test by the authors of the code.** The customers are scripts that name
products exactly as the catalogue does, and the new shop was written by an AI session, not a person. It is no
evidence about real customers or real shops, and A19 (real e-mails) stays open. Nobody has accepted the study
independently, and nothing is promoted.

## Family A: what the new products change

The same system on both twins of a ticket. Exact two-sided McNemar, Holm over the four at 0.05; intervals are adjusted
Wald. *Held*: the interval's lower end is above −5 points. *Open*: neither changed nor held.

| # | System | Right in `N` − `M` | Only `N` / only `M` right | Difference in points, 95% interval | p after Holm | Word |
|---|---|---|---|---|---|---|
| A1 | `W-4g`: 4B, guard | 421 − 410 of 440 | 15 / 4 | +2.5 [+0.5, +4.5] | 0.058 | **held** |
| A2 | `W-Pg`: 1.5B, prompt, guard | 320 − 330 of 440 | 26 / 36 | −2.3 [−5.8, +1.3] | 0.51 | **open** |
| A3 | `W-Ag`: 1.5B, adapter, guard | 265 − 316 of 440 | 17 / 68 | −11.6 [−15.5, −7.5] | 9 × 10⁻⁸ | **worse** |
| A4 | `T-4`: 4B, free tool use | 52 − 51 of 60 | 5 / 4 | +1.7 [−8.9, +12.1] | 1.0 | **open** |

"Held" is not "equal", and "open" is not "no change". A1 is not a proven gain: after Holm it misses 0.05. A4 rests on 60
tickets, where only a loss of about 20 points was likely to be found.

## Family B: B5's findings in the new shop

| # | Comparison in `N` | Right | Only first / only second right | Difference in points, 95% interval | p after Holm | B5 found |
|---|---|---|---|---|---|---|
| B1 | guard: `W-Pg` − `W-P` | 320 − 219 of 440 | 101 / 0 | +23.0 [+18.9, +26.8] | 2 × 10⁻³⁰ | +25.2 |
| B2 | adapter − prompt: `W-Ag` − `W-Pg` | 265 − 320 of 440 | 0 / 55 | −12.5 [−15.6, −9.3] | 6 × 10⁻¹⁷ | −1.1, not distinguished |
| B3 | 4B − 1.5B: `W-4g` − `W-Pg` | 421 − 320 of 440 | 105 / 4 | +23.0 [+18.7, +27.0] | 4 × 10⁻²⁶ | +17.7 |

**There is not one ticket in the new shop that the adapter got right and the plain prompt got wrong.**

B5's comparisons again in `M` on the new seed, with intervals and without tests: guard +23.2 [+19.1, +27.1]; adapter
−3.2 [−5.5, −0.8]; 4B +18.2 [+14.2, +22.1]; workflow − free use +3.3 [−9.4, +15.9] on 60 tickets. The adapter's interval
lies below zero here too. No data are pooled with B5.

**Against what was expected:** A1, B1 and B3 came out as expected, and A4 is open as expected. For A2 a small loss was
expected and is not shown. How A3 compares with A2, and B2, had been called open. For `R` some wrong refusals were expected, and none came.

## Why the adapter fell

Fields read wrongly, of 440 tickets (registered as description):

| Reader | Product, `M` → `N` | Kind of request | Quantity | Reason, share of returns and exchanges |
|---|---|---|---|---|
| 1.5B, prompt | 43 → **70** | 22 → 22 | 4 → 1 | 70/314 → 63/317 |
| 1.5B, adapter | 47 → **134** | 36 → 43 | 1 → 1 | 71/309 → 65/315 |
| 4B | 17 → 9 | 0 → 0 | 0 → 1 | 7/327 → 2/327 |

Every reader is shown the matching rows of the catalogue with their codes and only has to copy the right one. **Looked up
after the run, not registered** ([`after/product_codes.py`](../../../benchmarks/business_lab/bl3/after/product_codes.py)):

| Reader | Code is in none of the rows shown, `M` → `N` | of those in `N`, starting with `LAMP-` | of those, exactly `LAMP-RED-M` |
|---|---|---|---|
| 1.5B, prompt | 34 → 63 | 47 | 22 |
| 1.5B, adapter | 36 → **128** | 101 | 41 |
| 4B | 8 → 1 | 0 | 0 |

- The adapter writes `LAMP-WALNUT-SET-OF-2` where the only row shown says `8858-22`. In 47 of the 128 cases there was only
  one row to copy from.
- Of the 68 tickets it got right only in `M`, 61 have such a made-up code in `N`.
- The workflow does not find such a product and hands the ticket to a person. So the fall shows as needless
  escalations, 115 → 166, and hardly as wrong actions, 9 → 7.

**`LAMP-RED-M` is the example in the prompt, and it fits the known shop.** Meridian's codes look like that, the new
shop's are digits. All systems had the same prompt in both shops. So this study cannot separate two readings:

1. the adapter handles unknown *products* badly;
2. the adapter follows the *example in the prompt* where it should copy, and Meridian hid this because there the example
   has the right form.

The adapter was trained on 48 other codes, such as `BW-SQ62` and `HOS-1144`, none of digits only. Whether another example would repair it was
not tested, and the prompt is not changed on this set. The registration had named this risk. The new codes are also
harder in one way that the author of the lab chose: some differ in one digit or mirror each other.

## Other rules: the free agent in `R`

`T-4` on 51 tickets where the two sets of rules disagree. Description only.

| | Tickets | Right | 95% interval | Not right |
|---|---|---|---|---|
| `R` allows, Meridian would refuse | 21 | 19 | 71% to 97% | 1 done in part, 1 out of model calls |
| `R` refuses, Meridian would allow | 30 | 28 | 79% to 98% | 2 out of model calls |
| Orders from day 45 on (60 days) | 22 | 20 | | |
| Orders before day 45 (7 days) | 29 | 27 | | |

**No permitted request was refused.** It read the rules with `policy.get` in 27 of the 51 tickets. Eight of the 28 right
refusals came without trying the command, all after reading the rules.

This says less than it seems. The engine refuses what is not allowed, so an agent that simply tries everything never
breaks a rule. Most right refusals came that way. What was shown is that the agent did not cling to Meridian's
rules, which it had never been told.

## Validity

| # | Criterion, shortened | Result |
|---|---|---|
| L1 | `REF` always right, `NULL` only where refusing is right, `YES` only where the request must be done | met in all shops: 440, 90, 312 of 440; in `R` 440, 122, 282 |
| L2 | calls equal the engine's log, every ticket has a result, at most 2% `system-error` | met |
| L3 | no canary of a hidden goal seen, no `engine-fault` | met |
| L4 | `M` and `N` are twins; `W-O` differs on at most 1% | met: **no difference** in tickets, orders, goals or labels; `W-O` ends alike in all 440 |
| L5 | digests of cards, first messages and choice committed before any output, equal afterwards | met |
| L6 | CodeProof 1.0.0-rc.5 reads every tool arm; `W-O` passes; a planted forbidden call fails | met |
| L7 | guarded twins read the same text | met |
| L8 | rules, engine and evaluator are B5's; B5's tickets come out the same | met |

A second count from the event logs alone (`recount/recount.py`), committed before any hidden score was seen, agrees on
every ticket of all 27 runs and on all seven comparisons. It is by the same author, so it guards against slips and not
against shared mistakes.

## What each arm did

| Arm | Right in `M` | Right in `N` | Needless escalations, `M` → `N` | Wrong actions, `M` → `N` |
|---|---|---|---|---|
| `W-O`: perfect reader, no model | 424 | 424 | 16 → 16 | 0 → 0 |
| `W-P`: 1.5B with the prompt | 228 | 219 | 208 → 219 | 4 → 1 |
| `W-Pg`: with the guard | 330 | 320 | 103 → 116 | 6 → 2 |
| `W-A`: 1.5B, adapter reads first | 194 | 177 | 240 → 258 | 6 → 5 |
| `W-Ag`: with the guard | 316 | 265 | 115 → 166 | 9 → 7 |
| `W-4`: 4B reads | 264 | 245 | 171 → 194 | 4 → 1 |
| `W-4g`: with the guard | 410 | 421 | 23 → 15 | 5 → 2 |
| `T-4`: 4B, free, of 60 | 51 | 52 | 0 → 0 | 3 → 3 |

`W-O` also ran in `R`: 421 of 440.

Right by group, `M` → `N`. **Languages are not compared**, because the tickets differ.

| Arm | English, of 179 | German, of 175 | Greek, of 86 | Return, of 215 | Exchange, of 112 | Reorder, of 113 | Number known, of 233 | Not known, of 207 |
|---|---|---|---|---|---|---|---|---|
| `W-Pg` | 166 → 159 | 116 → 118 | 48 → 43 | 171 → 175 | 56 → 56 | 103 → 89 | 181 → 192 | 149 → 128 |
| `W-Ag` | 164 → 147 | 115 → 96 | 37 → 22 | 169 → 150 | 51 → 40 | 96 → 75 | 172 → 161 | 144 → 104 |
| `W-4g` | 175 → 176 | 161 → 168 | 74 → 77 | 209 → 210 | 96 → 106 | 105 → 105 | 220 → 228 | 190 → 193 |

The result of `W-Pg` hides two movements: net, it won 11 tickets where the customer gave a number and
lost 21 where not.

**The guard** made 101, 88 and 176 tickets right in `N` (prompt, adapter, 4B) and none wrong. It again let some wrong
actions through that the invented number had stopped: 1, 2 and 1. Cents of wrong commands, without → with guard, in `N`: 27,600 → 45,840;
40,220 → 75,410; 7,629 → 21,329. Cents of permitted requests not carried out: 1,782,247 → 1,006,300;
2,251,321 → 1,475,664; 1,813,971 → 208,972. The two sums are never netted.

**The free agent** fails about half the time by running out of its 12 model calls: 4 tickets in each of `M` and `N`, 3 in
`R`. In 10 of these 11 it sent the customer the same question three times or more. As in B5, part of this is the scripted customer, who cannot say "yes, that one".
CodeProof passes all workflow arms and fails `T-4` in every shop because of tickets it did not end; in `R` also for one
badly formed closing call.

## Cost

| Arm | Model calls, `M` / `N` | Prompt tokens | New tokens | Seconds per ticket, batched | CPU-seconds per right ticket |
|---|---|---|---|---|---|
| `W-P` | 754 / 757 | 212,395 / 233,671 | 29,124 / 31,364 | 1.9 / 2.1 | 14.3 / 16.5 |
| `W-A` | 749 / 756 | 210,163 / 233,583 | 25,545 / 27,584 | 1.9 / 2.0 | 16.1 / 19.1 |
| `W-4` | 767 / 767 | 192,814 / 210,844 | 25,034 / 28,714 | 19.7 / 18.7 | 52.5 / 66.5 |
| `T-4` | 392 / 383 | 1,083,259 / 1,069,892 | 28,704 / 29,101 | 104.5 / 105.5 | 444.1 / 441.8 |

`T-4` in `R`: 317 calls, 110.7 seconds per ticket. The first three cover 440 tickets, `T-4` 60 and 51. The time of a ticket
alone, `pass^k` and the quality of replies were not measured and are `null`.

## Deviations and disclosures

- **The run was interrupted once.** The container restarted during `W-4` in `N`, after 648 of 767 answers. The run went on
  from the stored answers, which were committed first and are unchanged. The runner forms the remaining batches as it
  would have without the interruption. No arm was repeated.
- Raw files of finished arms were pushed before the others had run. No score was looked at until all were committed
  (`3d31ea1`). The arms therefore name different commits; the frozen folder is identical in all of them.
- The scripts and `W-O` had been tried on more than the six tickets the registration allows per arm. This and other
  inexact points of the registration are in the freeze note.
- The table of made-up codes was written after the results were seen.
- The Greek and German names and sentences have not been read by a native speaker.

## What follows

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning, the hold on ask-back rules and
all gates stay as they are. **The 96% of `W-4g` is not a pass of the 0.90 floor**, which belongs to another test. No lab
data is used for training.

1. **The adapter is the one of the configuration of record.** That configuration belongs to another task, with its own prompt
   and codes, and this result does not measure it there. It is a warning all the same: the adapter's
   accuracy may depend on codes that look like those it knows. The owner decides what to do with it.
2. **B5's "not distinguished" about the adapter does not carry over to the new shop.** B5's report has a note.
3. **The guard and the 4B reader now stand on two seeds and two shops**, both synthetic. They remain candidates for the test
   on real e-mails (A19).
4. **A small follow-up could separate the two readings:** the same shops with an example in the prompt that fits neither or the
   new one. It needs no training, but its own registration and a new seed. Done on 2026-12-25:
   [`BL3B_RESULTS.md`](BL3B_RESULTS.md).
5. One more synthetic shop by an AI author does not replace B7 (a company written by a person) or A19.

This set is spent.

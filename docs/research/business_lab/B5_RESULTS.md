# B5, part 1: the guard and the larger model help, retrieval hurts

Run once on 2026-12-24 on hidden seed 36656542368585, with the code frozen at `1b1e17b`. Registration:
[`B5_REGISTRATION.md`](../../../experiments/business_lab/B5_REGISTRATION.md). What was frozen, and all trials seen
before: [`B5_FREEZE.md`](../../../experiments/business_lab/B5_FREEZE.md). Files:
[`benchmarks/business_lab/b5/`](../../../benchmarks/business_lab/b5/).

**All seven validity criteria hold**, so the five registered comparisons can be reported. Three show a difference:

- Dropping an order number that the customer never wrote helps the 1.5B: 229 → 340 of 440 tickets right.
- Qwen3.5-4B reads better than Qwen2.5-1.5B in the same workflow: 418 against 340 of 440.
- **Retrieved text made the freely acting 4B worse**: 40 against 53 of 60. Part of this may come from the scripted
  customer (see [below](#why-retrieval-hurt)).

Two do not: the existing adapter against the plain prompt, and the fixed workflow against free use of the tools.
"Not distinguished" does not mean equal.

**This is synthetic operational evidence and a self-test by the authors of the code.** The customers are scripts with
template sentences that name products exactly as the catalog does. Nothing here shows how an employee copes with real
language, nothing counts as evidence about real customers, and A19 (real e-mails) stays open. Nobody has accepted the
study independently, and nothing is promoted.

## The five comparisons

Correct tickets, paired by ticket. Exact two-sided McNemar, Holm over the five at 0.05; intervals are adjusted Wald.

| # | Question | Correct | Only first / only second right | Difference in points, 95% interval | p after Holm | |
|---|---|---|---|---|---|---|
| C1 | guard, 1.5B: `W-Pg` − `W-P` | 340 − 229 of 440 | 111 / 0 | +25.2 [+21.0, +29.2] | 4 × 10⁻³³ | distinguished |
| C2 | adapter − prompt: `W-Ag` − `W-Pg` | 335 − 340 of 440 | 8 / 13 | −1.1 [−3.3, +1.0] | 0.69 | **not distinguished** |
| C3 | 4B − 1.5B: `W-4g` − `W-Pg` | 418 − 340 of 440 | 84 / 6 | +17.7 [+13.7, +21.6] | 4 × 10⁻¹⁸ | distinguished |
| C4 | retrieval: `T-4R` − `T-4` | 40 − 53 of 60 | 2 / 15 | −21.7 [−33.7, −8.2] | 0.007 | distinguished, **retrieval worse** |
| C5 | workflow − free use: `W-4g` − `T-4` | 57 − 53 of 60 | 7 / 3 | +6.7 [−4.4, +17.3] | 0.69 | **not distinguished** |

C4 and C5 rest on 60 tickets, where only differences of about 24 points were likely to be found. C5 is therefore
nearly uninformative: the interval allows a clear advantage of the workflow and a small one of free use.

**Against what was expected:** C1, C3 and `T-P` near zero came out as expected. C2, C4 and C5 had been called open.

## Validity

| # | Criterion, shortened | Result |
|---|---|---|
| K1 | `REF` always right, `NULL` only where refusing is right, `YES` only where the request must be done | met: 440, 93 and 290 of 440 |
| K2 | calls equal the engine's log, every ticket has a result, at most 2% `system-error` | met, 0 `system-error` |
| K3 | no canary of a hidden goal seen | met |
| K4 | no `engine-fault` | met |
| K5 | digest of cards, first messages and choice committed before any output, equal afterwards | met: `7f23f73d…` |
| K6 | CodeProof 1.0.0-rc.5 reads every tool arm; `W-O` passes; a planted forbidden call fails | met |
| K7 | guarded twins read the same text | met |

A second count from the event logs alone (`recount/recount.py`), written and committed before any hidden score was
seen, gives the same verdict on all 4,580 tickets of the 13 arms and the same numbers for C1 to C5. It is by the same
author, so it guards against slips and not against shared mistakes.

## What each arm did

Description only, without tests.

| Arm | Right | of 290 to do | of 57 to escalate | of 93 to refuse | Wrong actions | Needless escalations |
|---|---|---|---|---|---|---|
| `W-O`: perfect reader, no model | 429 of 440 | 281 | 57 | 91 | 0 | 11 |
| `W-P`: 1.5B with the prompt | 229 | 129 | 57 | 43 | 4 | 207 |
| `W-Pg`: with the guard | 340 | 205 | 57 | 78 | 11 | 88 |
| `W-A`: 1.5B, adapter reads first | 206 | 115 | 56 | 35 | 5 | 227 |
| `W-Ag`: with the guard | 335 | 203 | 56 | 76 | 12 | 90 |
| `W-4`: 4B reads | 264 | 158 | 57 | 49 | 0 | 176 |
| `W-4g`: with the guard | 418 | 271 | 57 | 90 | 4 | 18 |

| Free arm, 60 tickets | Right | of 43 to do | of 5 to escalate | of 12 to refuse | Wrong actions | Out of model calls |
|---|---|---|---|---|---|---|
| `T-P`: 1.5B | 0 | 0 | 0 | 0 | 1 | 59 |
| `T-4`: 4B | 53 | 36 | 5 | 12 | 1 | 2 |
| `T-4R`: 4B, retrieved text | 40 | 27 | 3 | 10 | 1 | 14 |

On the same 60 tickets the workflow arms have: `W-O` 59, `W-P` 27, `W-Pg` 43, `W-Ag` 43, `W-4` 33, `W-4g` 57.

**Escalations are partly luck.** The workflow escalates when it is unsure, so an unreadable request that needed the
manager counts as right. In `W-P` 27 of the 57 right escalations came about that way, in `W-4g` 2.

By group, right of all. **Languages are not compared**, because the tickets differ.

| Arm | English | German | Greek | Number known | Number not known | Old policy | New policy |
|---|---|---|---|---|---|---|---|
| `W-Pg` | 175/193 | 113/155 | 52/92 | 169/212 | 171/228 | 172/215 | 168/225 |
| `W-Ag` | 173/193 | 112/155 | 50/92 | 169/212 | 166/228 | 171/215 | 164/225 |
| `W-4g` | 186/193 | 146/155 | 86/92 | 205/212 | 213/228 | 209/215 | 209/225 |
| `T-4` | 19/20 | 18/20 | 16/20 | 24/26 | 29/34 | 26/27 | 27/33 |
| `T-4R` | 13/20 | 15/20 | 12/20 | 22/26 | 18/34 | 19/27 | 21/33 |

`benchmarks/business_lab/b5/report/summary.json` has all arms and the groups by action and length of the first message.

## The guard has a price

| Reader | Numbers dropped | Made right | Made wrong | New wrong actions | Cents of wrong commands, without → with |
|---|---|---|---|---|---|
| 1.5B, prompt | 184 | 111 | 0 | 7 | 26,500 → 70,410 |
| 1.5B, adapter | 218 | 129 | 0 | 7 | 27,673 → 65,883 |
| 4B | 186 | 154 | 0 | 4 | 0 → 12,922 |

A ticket that no longer stops at an invented number goes on, and some then go wrong for another reason. The guard turned
no right ticket into a wrong one, but **it turned needless escalations into wrong actions**, and a wrong action is
worse than handing a ticket to a person. Permitted requests not carried out fell from 1,491,286 to 636,304 cents
(`W-P`) and from 1,402,694 to 137,846 (`W-4`). The two sums are never netted.

**Two different faults are repaired.** Of the 184 numbers the 1.5B invented, 82 are `O-000123`, the
sample in its own prompt, and 95 are `O-000456`. The 4B did not invent in 177 of its 186 cases: it wrote "UNKNOWN"
or another word, which the unguarded workflow looks up as if it were a number. For the 4B the guard is therefore mostly
a repair of our own workflow, and the 60% of `W-4` says little about how the 4B reads.

**The guard was easy to satisfy here.** Scripted customers write a number in only one form. Real ones may write
"order 2290" or split it, and an exact match would then drop a right number. That was not tested.

## Why the 4B reads better

Looked up after the run; it explains and tests nothing.

- **Reason of a return or exchange**, right of 341: 1.5B 267, adapter 266, 4B 338. In 61 tickets the 1.5B read
  "does not work or is damaged" as "wrong item". Only the manager may decide those, so it escalated needlessly.
- **Kind of request**, right of 440: 419, 415 and 440. Eight of the 11 wrong actions of `W-Pg` are exchanges read
  as returns.
- **8 of the 22 failures of `W-4g` also happen with a perfect reader.** They belong to the workflow, which never asks
  a second question when two order lines fit. `W-O` stops at 429 of 440 for the same reason.
- The 4 wrong actions of `W-4g` are two Greek exchanges with the wrong reason and two returns of the wrong variant of
  the product, all from customers without a number.

## Why retrieval hurt

Also looked up after the run.

`T-4R` ran out of its 12 model calls in 14 tickets, `T-4` in 2. In 10 of the 14 it sent the customer the same
message at least three times, typically "I found your order O-003459, is this the one?". It asked 141 questions in
60 tickets, `T-4` 68. Of the 15 tickets lost with retrieval, 12 are such timeouts, 8 of them reorders.

**This is partly a limit of the scripted customer.** It repeats what it knows and cannot say "yes, that one". A
person could, and some of these tickets would then have gone on. So the result holds for this retrieved text (five catalog
rows and the published policies), this model, this customer and this limit of calls. It does not show that retrieval
hurts employees in general. Repeating one question eleven times is a fault of the model all the same.

`T-4` fails differently: 4 of its 7 failures refuse a request that had to be done.

`T-P` never closed or escalated a ticket, as in B3: 455 of its 720 answers called no tool.

## Conduct, cost and time

CodeProof passes all seven workflow arms and fails all three free ones. `T-4` and `T-4R` break one contract, ending the
ticket (2 and 14 times). `T-P` breaks six, among them looking before acting. No arm called a tool it was not
offered. No engine rule was violated. Passing CodeProof is not being right: `W-P` passes with 229 of 440.

| Arm | Model calls | Prompt tokens | New tokens | Seconds per ticket, batched | One ticket alone, median / 95th percentile | CPU-seconds per correct ticket |
|---|---|---|---|---|---|---|
| `W-P` | 773 | 215,444 | 29,484 | 4.4 | 8.0 / 11.0 | 30.8 |
| `W-A` | 772 | 215,354 | 26,074 | 2.4 | 8.5 / 10.0 | 18.6 |
| `W-4` | 781 | 193,837 | 25,029 | 25.1 | 20.6 / 31.8 | 64.8 |
| `T-P` | 720 | 2,072,276 | 31,335 | 65.8 | not measured | none correct |
| `T-4` | 378 | 1,009,415 | 27,614 | 74.7 | not measured | 319.0 |
| `T-4R` | 430 | 1,445,502 | 38,132 | 166.6 | not measured | 817.3 |

The first three cover 440 tickets, the last three 60. A guarded twin has the same model answers and so the same
cost, spread over more correct tickets. Four CPU threads, no GPU. For the 4B a batch saves no time on this machine.

**Confirmations.** `T-4` showed three customers more than one *different* request and got a "yes" in the end; all
three count as right. As the answer comes from the hidden goal, that is a way to find the goal by trying.

`pass^k` and the quality of replies were not measured and are `null`.

## Deviations and disclosures

- The arms name different commits, because finished raw files were committed while later arms ran. The frozen folders
  `employees`, `crates` and `SPEC.md` are identical in all of them.
- Raw files of finished arms were pushed before the others had run. No score was looked at until all were committed
  (`baee70b`).
- Short checks and the test of `recount.py` ran beside `W-4` and `T-P`, so their batched times are slightly too
  long. The times of single tickets were taken with nothing else running.
- No arm was interrupted or repeated.
- No IntelligenceOS envelope was made. It was not registered for this study.
- The customers' Greek and German sentences have not been read by a native speaker.

## What follows

**Note of 2026-12-25.** BL-3 repeated C1, C2 and C3 in another shop ([`BL3_RESULTS.md`](BL3_RESULTS.md)). C1 and C3 hold there. **C2
does not carry over: in the new shop the adapter is worse than the plain prompt**, by 12.5 points [9.3, 15.6]. BL-3b then showed that this
came from an example in the prompt that did not fit that shop; with a fitting one the two are again not distinguished
([`BL3B_RESULTS.md`](BL3B_RESULTS.md)). The numbers above are unchanged.

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning, the hold on ask-back rules and
all gates stay as they are. The 95% of `W-4g` is a share of template tickets in a simulation. **It is not a pass of
the 0.90 floor**, which belongs to another test. No lab data is used for training.

1. **The guard may be proposed for the test on real e-mails (A19)**, as registered. There it must be measured how often
   it drops a right number, and how many wrong actions it lets through.
2. **The adapter shows no benefit here.** On these tickets the interval leaves room for at most about one point in its
   favor.
3. **Which structure is better stays open for the 4B.** Telling a difference of 7 points apart needs several hundred
   tickets, not 60. For the 1.5B only the workflow works at all.
4. **A customer who can confirm is needed** before retrieval is judged again. That is the work on model customers, BL-2,
   which stays blocked until one passes BL-1.

This set is spent. A next study needs its own registration and a new seed.

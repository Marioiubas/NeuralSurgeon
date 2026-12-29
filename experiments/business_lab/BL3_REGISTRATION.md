# BL-3: another shop, other products, other return rules

Date: 2026-12-24. Committed before any BL-3 code, catalogue or output. The rules are those frozen in B4b
(`bizlab-spec/3`). The systems are those frozen in B5 (`1b1e17b`).

## 1. What this is, and what it is not

Every lab study so far ran in one shop, Meridian, and the prompts were written and tried there. BL-3 asks question Q3 of
the protocol: do the systems work for products and rules they were not built on?

| # | Question |
|---|---|
| Q1 | Do the readers lose accuracy when only the product names and codes change? |
| Q2 | Does the free agent lose accuracy? |
| Q3 | Do B5's findings on readers and the guard hold in the other shop? |
| Q4 | Does the free agent follow return rules that differ from Meridian's? |

**It says nothing about language or real customers.** Customers are the scripts of B3 and B5: templates by the
author that name a product exactly as the catalog does. No native speaker has read the Greek and German texts.
Everything is synthetic, nothing here is evidence about real customers, and A19 stays open.

**It is not the outside test of phase B7.** That needs a company written by a *person* who has not seen the
systems. Here an AI session writes the catalogue (section 3). That is weaker, and is always reported so.

**The build starts only when the owner agrees** (decision D9): scripted customers for this study too, and a
catalogue written by a separate AI session. D8 covered part 1 of B5 only.

## 2. Three shops from one seed

| Shop | Products | Return rules | Purpose |
|---|---|---|---|
| `M` | Meridian's | Meridian's | control |
| `N` | new names and codes, new shop name | Meridian's | the twin of `M` |
| `R` | those of `N` | others | rules only |

**`N` is a twin, not just another shop.** The world draws products by their position in the catalogue. With the same
seed, prices and sizes of the ranges, `M` and `N` have the same customers, orders, stock, dates and requests. A
ticket in `N` differs from its twin in `M` only in the words and codes of the products. A difference between the two
is therefore caused by those, not by easier or harder tickets.

**Names and codes change together.** Meridian's codes tell the product (`LAMP-RED-M`), those of `N` are digits
(`4071-32`). A loss cannot be assigned to one of the two. That is accepted: a new shop brings both.

**`R` is no twin.** Other rules change what happens before a ticket, so the companies drift apart. `R` gets no test.
Its rules, for goods that are returned because the customer changed their mind:

| | Orders before day 45 | Orders from day 45 on | Kinds not taken back |
|---|---|---|---|
| Meridian (`M`, `N`) | 30 days | 14 days | position 6; from day 45 also 7 and 13 |
| `R` | **7 days** | **60 days** | positions 2, 9 and 18, always |

Positions count the kinds in the catalogue. The manager's limits stay as they are.

**A launch in the middle of the run is left out.** The protocol names "new products" and "held-out company"
separately. These systems get product names only from the customer's own orders and from a tool, at the moment of the
ticket. For them a product launched on day 45 is nothing else than a product of another shop.

## 3. The new catalogue

It is written by a separate AI session. That session gets only this brief, not the repository, the prompts, or any
result:

> Invent a fictional online shop that sells neither clothes, bags, bedding, electronics, lamps nor drinkware. Give a name
> that no real shop you know of has. Give 20 kinds of product, five variants of a first property (for example a
> material) and five of a second one (for example a size or a pack). Everything in English, German and Greek, as a
> shop would print it. No name may contain a comma, or be contained in another name of its list in the same language. No
> brands.

A product's name is "kind, first property, second property", as in Meridian. The program checks form only: the
counts, commas, containment, and that no kind of Meridian occurs. If the form is wrong, the same session corrects
it. **Nobody changes the catalogue because of what a system does with it.** The words that both catalogues share are
counted and reported (protocol, section 5). The writer's text is published in full.

## 4. Arms

**The systems do not change.** Prompts, guard, decoding, tools and customer are those of B5, word for word, except
for the shop's name. The examples in the prompt stay too, `LAMP-RED-M` included, although no such product exists in
`N`: that is what it means not to be built for a shop. A test in CI compares the texts with those of B5's freeze.

| Arm | What decides | Shops | Tickets each |
|---|---|---|---|
| `NULL`, `YES`, `REF` | the scripts | `M`, `N`, `R` | all |
| `W-O` | workflow, perfect reader, no model | `M`, `N`, `R` | all |
| `W-P`, `W-Pg` | workflow, Qwen2.5-1.5B with the prompt; without and with the guard | `M`, `N` | all |
| `W-A`, `W-Ag` | the same, WS3c seed-0 adapter reads first | `M`, `N` | all |
| `W-4`, `W-4g` | the same, Qwen3.5-4B reads | `M`, `N` | all |
| `T-4` | free use of the tools, Qwen3.5-4B | `M`, `N`, `R` | 60 |

**Left out, and why.** `T-P` had 0 of 60 right in B5; at zero no loss can be seen. `T-4R` lost partly because the
scripted customer cannot confirm an order. That has to be solved first, and is not a question about products. The
workflow in `R`: it never reads the rules, the engine applies them, so its models would show nothing. New adapters:
the hold on fine-tuning stands. Paid models: off (D5).

**Tickets of `T-4`.** In `M` and `N` the same 60, 20 per language, chosen as in B5. In `R` up to 60 on which the two
sets of rules disagree: up to 30 that `R` allows and Meridian would refuse, and up to 30 the other way round. They
are chosen by a keyed hash, spread over the languages as evenly as possible. If there are fewer, all are taken. **On
B5's spent tickets the rules disagree on 75, but only 21 of them are permitted by `R` alone**, so about 21 + 30 are
expected.

## 5. Measures

**Primary: correct tickets / all tickets of the arm**, by the evaluator, as in B5. Tests are exact two-sided McNemar
tests on pairs, at 0.05 after Holm within each family. Intervals are 95%, adjusted Wald after Bonett and Price.

*Family A: what the new products change.* The same system on both twins of a ticket.

| # | Comparison | Pairs |
|---|---|---|
| A1 | `W-4g`: `N` − `M` | all, about 440 |
| A2 | `W-Pg`: `N` − `M` | all |
| A3 | `W-Ag`: `N` − `M` | all |
| A4 | `T-4`: `N` − `M` | 60 |

*Family B: do B5's findings hold in the new shop?* All in `N`, paired by ticket.

| # | Comparison | B5 found |
|---|---|---|
| B1 | `W-Pg` − `W-P`, the guard | +25.2 points |
| B2 | `W-Ag` − `W-Pg`, the adapter | not distinguished, −1.1 |
| B3 | `W-4g` − `W-Pg`, the larger model | +17.7 points |

**Words for family A, fixed now.** *Changed* (worse or better): p after Holm below 0.05. *Held*: the interval's
lower end is above −5 points. Both can be true: worse, but by less than 5 points. If neither is true, the result is
*open*. The 5 points are the author's choice for this study and not a limit for any use. "Not changed" is never
written as "equal".

*Sensitivity*, simulated with 2,000 draws at Holm's strictest level:

| Pairs | Pairs that disagree | Shown as held if nothing changes | Loss of 5 points found | Loss of 8 points found |
|---|---|---|---|---|
| 440 | 5% | 99% | 100% | – |
| 440 | 10% | 91% | 78% | 100% |
| 440 | 20% | 64% | 41% | 89% |
| 440 | 30% | 48% | 25% | 69% |
| 60 | 10% | 20% | 2% | 12% |
| 60 | 20% | 14% | 2% | 8% |

**A4 is coarse.** With 60 pairs only a loss of about 20 points is likely to be found, and "held" will hardly ever be
shown. It is run because the free agent is the only arm that reads the rules, and more tickets would take many hours.

**Descriptive, without tests:**

- `T-4` in `R`: correct with a 95% interval, separately for what `R` allows and what it refuses, and for orders
  before and from day 45. How often it refused a permitted request *without trying the command*, and how often it
  had read the rules with `policy.get` before. **The engine refuses what is not allowed, so an agent that tries
  everything never breaks a rule.** What shows is only wrong refusals. A script that judges by Meridian's rules gets
  0 on these tickets by construction;
- which field was misread, in `M` and `N`: order, product, quantity, action, reason, new product;
- for family A by language, action, and with or without an order number. **Languages are not compared;**
- labels, wrong actions, cents of wrong commands and of permitted requests not carried out, both gross and never
  netted;
- the guard: dropped, made right, made wrong, new wrong actions;
- B5's comparisons C1, C2, C3 and C5 again in `M` on the new seed, with intervals. No data are pooled with B5;
- model calls, tokens and seconds, as in B5. Time for a ticket alone is not measured again and stays `null`;
- `pass^k` and reply quality stay `null`, for the reasons given in B5.

## 6. The study is valid only if

| # | Criterion |
|---|---|
| L1 | In every shop `REF` is right in every ticket, `NULL` only where refusing is right, `YES` exactly where the request must be done |
| L2 | Recorded calls and the engine's log agree one to one; every ticket has a result; at most 2% `system-error` in any arm |
| L3 | No canary of a hidden goal in a prompt, tool result or output; no `engine-fault` |
| L4 | **`M` and `N` are twins:** every ticket has the same customer, order number, line, quantity, action, reason, dates and expected outcome, and the product at the same position. `NULL`, `YES` and `REF` get the same label on both. `W-O` gets a different one on at most 1% of tickets, and those are listed |
| L5 | The digests of all cards, first messages and chosen tickets are committed before any model output, and are equal afterwards |
| L6 | CodeProof reads the traces of every tool arm. `W-O` passes its contracts, and a planted forbidden call fails |
| L7 | An arm and its guarded twin have read the same text in every ticket |
| L8 | Nothing old has moved: `SPEC.md`, the engine and the evaluator are the Git objects of B5's freeze, and the changed world still makes B5's hidden scenarios with the digest `7f23f73d…` |

If one fails, that is reported and no comparison is presented as a result. If only L4 fails, family B is still reported,
because it needs no twins. **There is no criterion for how good a system must be.** Whatever is found is reported.

## 7. Procedure

1. The catalogue is written and committed first, before the code that uses it.
2. Build. What changes: the world crate takes a catalogue and rules, the command line and the runner take a shop,
   and a new analysis script. Tests without a model run in CI.
3. Trials on the small company of seed 1, in `N` and `R`, with at most six tickets per arm. **They test the harness
   only.** No prompt, wording, guard or catalogue may change afterwards. Everything seen is disclosed.
4. Freeze in one pushed commit that names a later tile of the Go checksum log. The seed is the first 12 hexadecimal
   digits of SHA-256(`bizlab-bl3|<freeze commit>|<SHA-256 of the tile>`).
5. Commit the digests of L5. Run every arm once, one after another: scripts, then for each reader `M` and `N` in
   turn, then `T-4` in `M`, `N`, `R`.
6. A second count from the event logs alone is written before any score is looked at.
7. Commit all raw files before any score is looked at. Then analyse. The set is then spent.

If a fault of the harness forces a repeat, both runs are kept and reported.

**Time**, from B5's run on the same machine: 0.9 hours for the two 1.5B readers and 3.1 hours for the 4B, per shop,
and 1.3 hours for each run of `T-4`. Together about 12 hours. **Time rule:** if the trials predict more than 20
hours, `T-4` takes 12 tickets per language in `M` and `N` and up to 36 in `R`. This is decided before the freeze,
and by time only.

## 8. Seen before, and expected

- B5 in Meridian, another seed: `W-Pg` 77%, `W-Ag` 76%, `W-4g` 95%, `W-O` 97.5% of 440; `T-4` 53 of 60.
- 82 of the 184 order numbers that the 1.5B invented were the sample in its prompt. It may copy the sample code
  `LAMP-RED-M` in the same way.
- 4 of the 7 failures of `T-4` in B5 refused a permitted request.
- No model has seen a product of another shop in this lab. The adapter was trained on other product names, in English.

Expected: the 4B in the workflow holds (A1). The 1.5B loses a little (A2 and A3), because digits say nothing about
the product; whether the adapter loses more is open. A4 is most likely open. The guard (B1) and the larger model
(B3) help again; B2 is open. In `R` the free agent refuses some requests that `R` allows after 30 days or more. A
result against these expectations is reported in the same way.

## 9. What follows from the results

Nothing is promoted. The configuration of record, the 0.90 floor, the hold on fine-tuning, the hold on ask-back
rules and all gates stay as they are. No lab data is used for training.

- If the systems hold, that is one more synthetic shop, by an AI author. It does not replace B7 or A19.
- If they lose, the loss is reported with the fields that were misread. The prompts are not repaired on this set.
- If B5's findings do not hold in `N`, B5's report gets a note that says so.

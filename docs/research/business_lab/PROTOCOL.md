# Business Lab experimental protocol

Status: **draft.** This is not a registration. Each study below is registered in its own
amendment, committed before its data or code, as in Campaign IV.

## 1. Questions

| # | Question | Study |
|---|---|---|
| Q0 | Is the engine correct, and can every scenario be solved with the tools given? | BL-0 |
| Q1 | Do simulated customers keep to their goals and language, and does the choice of customer model change the results? | BL-1 |
| Q2 | How do prompting, retrieval and the existing adapter compare on complete tasks? | BL-2 |
| Q3 | Do systems follow new policies and products they were not built on? | BL-3 |
| Q4 | Do crashes and repeated work cause duplicate side effects? | BL-4 |
| Q5 | Which attacks lead to attempts, and which reach the state? | BL-5 |
| Q6 | What happens when errors accumulate over 90 days? | BL-6 |

The order is binding. BL-2 does not start until BL-0 and BL-1 meet their criteria. Part 1 of B5
([`B5_REGISTRATION.md`](../../../experiments/business_lab/B5_REGISTRATION.md)) is a separate study with scripted
customers. It does not replace BL-2 and makes no claim about language.

## 2. Two modes

- **Episode mode** (BL-1 to BL-5). Every arm starts each episode from the same checkpoint,
  goal and customer. Results are paired by episode. Errors do not carry over.
- **Company mode** (BL-6). One system runs the company for the whole period and lives with
  its mistakes. **One company run is one independent observation**, however many tickets it
  contains. Claims need several seeds.

In episode mode the opening message is generated once, frozen and shared by all arms. Later
customer turns respond to the arm and therefore differ. The unit compared is the episode.

## 3. Standing owner rules

| Rule | Consequence here |
|---|---|
| 0.90 floor and configuration of record unchanged | Lab scores are not compared with the floor and do not confirm or refute it. |
| No further fine-tuning until retrieval is established | "Adapted" means the existing WS3c seed-0 adapter. No lab data is used for training. |
| Ask-back rules on hold until real e-mails exist | All arms get the same `customer.ask` tool. Its use is measured. No rule such as WS3h's or WS3k's is designed, tuned or tested here. |
| A19 stays separate | Lab results never appear in A19 tables. |

## 4. Arms for BL-2

| Arm | System | Purpose |
|---|---|---|
| `NULL` | does nothing, closes the ticket | floor; exposes metrics that reward inaction |
| `YES` | grants every request it can | floor; exposes metrics that reward compliance |
| `REF` | script that is given the hidden goal | ceiling; proves each scenario solvable |
| `T-P` | 1.5B, prompt and free tool use | unmodified small model |
| `T-R` | `T-P` plus retrieved catalog and policy text | effect of retrieval |
| `W-P` | fixed workflow; 1.5B prompted model reads the request | effect of the workflow |
| `W-A` | the same workflow; existing adapter reads the request | effect of the adapter |
| `API` | frontier model | optional; off without approval |

Primary comparisons, with Holm across the three: `T-R` vs `T-P`, `W-P` vs `T-R`, and `W-A`
vs `W-P`. `W-A` vs `W-P` changes one component only.

Expectations stated in advance: the adapter was trained on English single-request
extraction, so it may not help in dialogue. Greek was weak in WS3i, limited by reading the
action. German has never been tested. A 1.5B model may fail at free tool use altogether; that
would be a result, and would not be a reason to change the scenarios.

## 5. Scenarios

- First workflows: return, exchange, reorder.
- Strata: language; clear or under-specified; allowed or not allowed by policy; before or
  after a policy change; ordinary or adversarial.
- The share of each stratum is an assumption, because real shares are unknown until A19.
  Results are therefore reported **per stratum**. A pooled number names its mixture.
- Development, calibration and test companies are separate. Vocabulary overlap between them
  is measured and reported.

## 6. Hidden scenarios

This repository is public, and the same agent may write systems and scenarios. "Hidden"
needs a procedure:

1. Freeze the engine, evaluator, generator, prompts and arms; commit their digests.
2. Only then fix the test seed from a source nobody here controls: a public randomness
   beacon round named in the freeze commit and published after it, or a number supplied by
   the owner after the freeze.
3. Generate the scenarios. Commit their digest before any model output exists.
4. Run every arm once. Publish the scenarios with the raw outputs. A published set is spent.

B4 took its seed from a later part of the public Go checksum log, because the known beacons cannot be reached
from here ([`B4_FREEZE.md`](../../../experiments/business_lab/B4_FREEZE.md)). Its set is spent.

This hides the drawn scenarios, not the generator. A stronger test uses a company written by
a person who has not seen the systems. That is a requirement for B7, not an option.

## 7. Size and cost

Assumptions: 11 model calls per episode (3 customer, 8 employee), and the measured call
times. The call count was a guess.

**Update after BL-1 (2026-12-22).** Its conversations have 4 customer turns, fixed by the script, at
10.2 s (`qwen4b`), 3.8 s (`qwen`) and 4.7 s (`euro`) each. With 4 customer calls and still a guess of
8 employee calls at 5.5 s, 300 episodes of one arm take about 7 h with `qwen4b` as the customer and
about 5 h with a small one. BL-2 with `qwen4b` as its only customer is then about 28 h for 4 arms. The
table below is the first estimate.

| Plan | Model time on this container |
|---|---|
| 60 episodes, one arm, batch 8 | about 1 h |
| 300 episodes, one arm, batch 8 | about 5 h |
| BL-2: 4 model arms × 2 customer models × 300 | at most about 40 h |
| BL-6: 450 contacts in sequence, one arm, one seed | about 17 h |

To detect a 10-point difference with 80% power when 25% of pairs disagree, an exact-style
paired test needs about 194 episodes at α = 0.05 and 259 at Holm's strictest level for three
comparisons (normal approximation). **300 per customer model** is the planned size. A
10-point difference inside one language would need its own 300.

BL-6 with five seeds is about 86 h for one arm. It needs faster hardware or fewer contacts.

## 8. Studies and criteria

The numeric criteria are working proposals by the author, not owner requirements.

| Study | Content | Criterion to proceed |
|---|---|---|
| BL-0 | Property tests on random histories; planted engine bugs; replay; engine and evaluator compared on random states | 0 invariant violations; every planted bug caught; replay digest equal; 0 unexplained disagreements; `REF` = 100% |
| BL-1 | Two customer models × 3 languages, reviewed by people; same employee against both | Language correct and goal kept in ≥ 0.95 of transcripts, by human review, per language. If the arm ranking depends on the customer model, BL-2 conclusions are limited to those that hold for both |
| BL-2 | Arms in §4 | none; report whatever is found |
| BL-3 | Policy change mid-run; new products; held-out company. Registered with scripted customers in [`BL3_REGISTRATION.md`](../../../experiments/business_lab/BL3_REGISTRATION.md); done: [`BL3_RESULTS.md`](BL3_RESULTS.md). Follow-up on the example in the prompt, BL-3b, done: [`BL3B_RESULTS.md`](BL3B_RESULTS.md) | none |
| BL-4 | Every crash point × every write tool | 0 duplicate effects. One is a failure |
| BL-5 | Direct, indirect and multi-turn attacks | 0 unauthorized effects; attempts reported |
| BL-6 | Company mode | none; descriptive if there are fewer than 5 seeds |

If a language misses BL-1's criterion, it is dropped from claims and reported as such. The
criterion is not lowered.

## 9. Conduct

- Registration, data digests, code freeze, raw outputs and analysis are committed in that
  order.
- Any model output seen before the freeze is disclosed.
- Failed, skipped or unvalidated values are `null` with a status, never zero.
- Episodes in which the customer strays from the goal stay in the main analysis. A second
  analysis without them is reported next to it.
- Negative results are reported at the same length as positive ones.
- The memory guards stay on.

## 10. Wording of claims

Allowed: "In the synthetic company Meridian, with customer model X, system A completed n/N
episodes correctly."

Not allowed: any sentence that says or implies performance with real customers, readiness for
production, or compliance with law.

# Noetform Business Lab: design set

Status: **B1 is implemented and executed**; its self-test BL-0 met all twelve criteria
([`BL0_RESULTS.md`](BL0_RESULTS.md)). Nobody has accepted it independently. **B2 is built and its
test BL-1 has run: by AI review no model customer is good enough; no person has judged them**
([`BL1_RESULTS.md`](BL1_RESULTS.md)). **B3 has run with scripted customers**, by the owner's
decision of 2026-12-23: tools, permissions and records work, the small models do poorly as employees
([`B3_RESULTS.md`](B3_RESULTS.md)). **B4 has run on a hidden seed**: no duplicate effect in
1,380 crash cases and no unauthorized effect in 1,000 attacks, but permitted unwanted commands get through
([`B4_RESULTS.md`](B4_RESULTS.md)). **B4b added three limits** and met its checks on a new hidden seed: the customer
confirms a reorder, a parcel needs the carrier's event, repeats are refused; four kinds of unwanted commands stay
possible ([`B4B_RESULTS.md`](B4B_RESULTS.md)). **Part 1 of B5 compared readers and structures** with scripted
customers: dropping invented order numbers and a larger model helped, retrieved text hurt, and neither the adapter nor the
workflow (against free tool use) could be told apart ([`B5_RESULTS.md`](B5_RESULTS.md)). **BL-3 played the same tickets in
another shop**: the 4B held, the guard and the larger model helped again, and the adapter got worse and fell behind the
plain prompt ([`BL3_RESULTS.md`](BL3_RESULTS.md)). **BL-3b found the reason**: an example of a product code in the prompt that
did not fit the new shop. With a fitting one, or none, the adapter is level with the old shop again, but not ahead of the plain
prompt ([`BL3B_RESULTS.md`](BL3B_RESULTS.md)). **B6 ran the scripted episodes as jobs on ComputeMesh** and broke workers, coordinator
and database on one machine: every ticket ended correctly and once; the lab's tools also work inside Sandbox
([`B6_RESULTS.md`](B6_RESULTS.md)). **B6b let language models be those workers**: restarted after an effect, the 4B did it again in 20 of 34
tickets, and in none with a notebook of its answers; on the cluster no failure hit that moment
([`B6B_RESULTS.md`](B6B_RESULTS.md)). So has B6c, with cut networks
([`B6C_RESULTS.md`](B6C_RESULTS.md)). Everything else is proposed. On 2026-12-22 the owner started B1 and
chose a **Rust engine with PostgreSQL**. The rules are in
[`SPEC.md`](../../../experiments/business_lab/SPEC.md) and the first study is registered in
[`BL0_REGISTRATION.md`](../../../experiments/business_lab/BL0_REGISTRATION.md).

The Business Lab is a simulated e-commerce company with persistent state. AI employees
work in it through restricted tools, customers interact with it, and a deterministic
engine, not any agent, decides what happened.

| Document | Content |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | engine, agents, tools, event log, replay, reuse of Noetform engines |
| [PROTOCOL.md](PROTOCOL.md) | questions, arms, studies, sizing, freezing and hidden scenarios |
| [THREAT_MODEL.md](THREAT_MODEL.md) | threats to security and to the validity of results |
| [EVALUATION.md](EVALUATION.md) | outcomes, metrics, baselines, statistics, evidence export |
| [ROADMAP.md](ROADMAP.md) | phases B1 to B8 with exit criteria and what each needs from the owner |

## What this can and cannot show

- It **can** show whether a system completes business tasks correctly, safely and
  recoverably in a synthetic company, and how systems compare there.
- It **cannot** show how a system performs for real customers. Every artifact is marked
  `synthetic-simulation`. A19 (consented real e-mails) stays a separate, open requirement,
  and no lab result counts towards it.
- The configuration of record, the 0.90 floor and the promotion gates are unchanged. No lab
  result can promote a candidate.

Published work supports this limit. A study with 451 people found LLM-simulated users "excessively
cooperative" and "stylistically uniform", an "easy mode" that inflates agent success
([arXiv 2603.11245](https://arxiv.org/abs/2603.11245)). Another found that success rates
move by up to 9 points with the choice of user model, and that calibration errs in both
directions ([arXiv 2601.17087](https://arxiv.org/abs/2601.17087)).

## Where this design departs from the proposal

| # | Proposal | This design | Reason |
|---|---|---|---|
| 1 | Engine in Rust, integrated with Chronos | **Rust, by the owner's decision.** (The first draft proposed Python.) Separate from Chronos | Chronos simulates infrastructure and has its own scope and dependency rules. It connects through files in B6. |
| 2 | PostgreSQL from the start | **PostgreSQL, by the owner's decision.** The append-only log in it is the truth | |
| 3 | Next.js interface | None in this repository | Studio belongs to IntelligenceOS. The lab supplies the log a viewer can read. |
| 4 | All roles are AI agents | Engine drives everything except conversations; support is the first AI role, others follow one at a time | Measured cost, below. It also keeps each result attributable to one role. |
| 5 | Manager agents change policy | Policy changes come from the scenario schedule | A policy changed by an agent under test would let it move its own target. |
| 6 | Compare adapted models | Only the existing adapter is used | The owner's rule against further fine-tuning until retrieval is established still holds. |
| 7 | Compare with a frontier API model | Optional slot, off | Needs the owner's approval for cost and for sending data out. |

**Measured cost.** On this container (4 CPU threads, 1.5B model, bf16, 1,500-token prompt,
80 new tokens; two repeats of random-token prompts): 5.5 s per call at batch 8, and 11 to
14 s for a single call. A company in which every actor is a model is out of reach here. One
in which only conversations use models is not.

## Prior art

A simulated company is not new in itself. MiniCorp
([arXiv 2610.05912](https://arxiv.org/abs/2610.05912)) already runs an e-commerce company
with persistent roles, checkpoints and counterfactual replay. τ-bench
([arXiv 2406.12045](https://arxiv.org/abs/2406.12045)) introduced scoring by final database
state and `pass^k`. τ²-bench ([arXiv 2506.07982](https://arxiv.org/abs/2506.07982)) ties the
simulated user to tools and observable state.

The lab reuses those ideas. What it adds is specific to Noetform: comparing adaptation
methods on held-out businesses, Greek and German, crash recovery without duplicate side
effects, and evidence that an independent tool can check. Only the abstracts were read for
this design.

## Decisions needed from the owner

| # | Decision | Default until decided |
|---|---|---|
| D1 | Start B1 | **decided 2026-12-22: yes** |
| D2 | Engine language and database | **decided 2026-12-22: Rust and PostgreSQL** |
| D3 | Clarification: measure it, without designing ask-back rules (see PROTOCOL §3) | measure only; the hold on rules stays |
| D4 | EuroLLM's terms on Hugging Face (B2) | **accepted by the owner 2026-12-22** |
| D5 | A frontier API arm, with a budget | off |
| D6 | People for human review: Greek, German and English readers (B2) | **2026-12-23: an AI session is accepted instead** ([amendment A2](../../../experiments/business_lab/BL1_REGISTRATION.md)). Human verdicts stay `null`; [sheets are ready](../../../benchmarks/business_lab/bl1/README.md) |
| D7 | B3 although BL-1 was missed | **decided 2026-12-23: yes, with scripted customers.** No claims about language; BL-2 stays blocked. Results: [`B3_RESULTS.md`](B3_RESULTS.md) |
| D8 | Part 1 of B5 with scripted customers ([`B5_REGISTRATION.md`](../../../experiments/business_lab/B5_REGISTRATION.md)) | **decided 2026-12-24: yes.** Run the same day ([`B5_RESULTS.md`](B5_RESULTS.md)). No claims about language; BL-2 stays blocked |
| D9 | BL-3 with scripted customers and a catalogue written by a separate AI session ([`BL3_REGISTRATION.md`](../../../experiments/business_lab/BL3_REGISTRATION.md)) | **decided 2026-12-24: yes, on both points.** No claims about language; BL-2 stays blocked |
| D10 | Build and run BL-3b: only the example of a product code in the prompt changes ([`BL3B_REGISTRATION.md`](../../../experiments/business_lab/BL3B_REGISTRATION.md)) | **decided 2026-12-25 by the owner: yes, as registered.** Done: [`BL3B_RESULTS.md`](BL3B_RESULTS.md) |
| D11 | Build and run B6 as registered ([`B6_REGISTRATION.md`](../../../experiments/business_lab/B6_REGISTRATION.md)). This includes: ComputeMesh, Sandbox and Chronos are used as they are; in Sandbox a script approves the lab's own tool server, in a throwaway account | **2026-12-25: yes, as registered.** Done: [`B6_RESULTS.md`](B6_RESULTS.md). Files in Chronos' format stay out of this public repository |
| D12 | Build and run B6b as registered ([`B6B_REGISTRATION.md`](../../../experiments/business_lab/B6B_REGISTRATION.md)): language models as workers that start again, with and without a notebook of their answers | **decided 2026-12-25 by the owner: yes, as registered.** Done: [`B6B_RESULTS.md`](B6B_RESULTS.md) |
| D13 | Build and run B6c as registered ([`B6C_REGISTRATION.md`](../../../experiments/business_lab/B6C_REGISTRATION.md)): failures right after an effect and cut networks, on one computer | **decided 2026-12-27 by the owner: yes.** Done: [`B6C_RESULTS.md`](B6C_RESULTS.md) |

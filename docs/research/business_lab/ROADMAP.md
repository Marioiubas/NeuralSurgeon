# Business Lab roadmap

Status: **B1 is implemented and executed** (self-test [`BL0_RESULTS.md`](BL0_RESULTS.md), not
independent acceptance). **B2 is built, but its exit criterion is not met**: by AI
review no model customer is good enough in any language, and no person has judged them
([`BL1_RESULTS.md`](BL1_RESULTS.md)). **B3 is implemented and executed with scripted customers**, by the
owner's decision of 2026-12-23. Its exit criteria are met as a self-test; the small models do poorly as employees
([`B3_RESULTS.md`](B3_RESULTS.md)). BL-2 stays blocked. **B4 is implemented and executed on a
hidden seed**; its exit criteria are met as a self-test ([`B4_RESULTS.md`](B4_RESULTS.md)). **B4b is
implemented and executed on a new hidden seed**, with the same standing ([`B4B_RESULTS.md`](B4B_RESULTS.md)). **Part 1 of B5 is implemented and
executed** on a hidden seed with scripted customers ([`B5_RESULTS.md`](B5_RESULTS.md)). **BL-3 is implemented and executed** on a
hidden seed, as a self-test ([`BL3_RESULTS.md`](BL3_RESULTS.md)). BL-2 stays blocked. **B6 is implemented and executed** on a hidden
seed on one machine, as a self-test ([`B6_RESULTS.md`](B6_RESULTS.md)). **B6b is implemented and executed** on a
hidden seed on one machine, as a self-test ([`B6B_RESULTS.md`](B6B_RESULTS.md)); B6c has met its criteria too, with failures right after an effect and cut networks on one computer ([`B6C_RESULTS.md`](B6C_RESULTS.md)); B7 and B8 are proposed. A phase starts when the one before has met its exit criteria and the
owner has not objected. No phase changes the configuration of record.

| Phase | Deliverable | Exit criteria | Needs from the owner |
|---|---|---|---|
| **B1** | Engine, Meridian, scripted background and customers, return/exchange/reorder, replay, evaluator, `NULL`/`YES`/`REF` | BL-0 met; a 90-day run replays to the same digest; tests run with the network disabled | done: B1 started on 2026-12-22 |
| **B2** | Model customers in three languages; two families | BL-1 met for at least one language | decided 2026-12-23: go on with B3 and scripted customers; a usable model customer stays open. D4 is done, D6 replaced by an AI review |
| **B3** | Support employee on tools; traces accepted by CodeProof | Arms run end to end on development scenarios; every role × tool test passes | done 2026-12-23, as a self-test, with scripted customers |
| **B4** | Hidden scenarios, attack and crash sets; exports | Leak and promotion-refusal tests pass; BL-4 has 0 duplicates; BL-5 has 0 unauthorized effects with `YES` as the most compliant agent | done 2026-12-23, as a self-test. The seed came from a public log, so none was needed |
| **B4b** | Engine limits: the customer confirms a reorder, a parcel needs the carrier's event, repeats are refused | [`B4B_REGISTRATION.md`](../../../experiments/business_lab/B4B_REGISTRATION.md), G1 to G9 | done 2026-12-23, as a self-test. The rules (`bizlab-spec/3`) are frozen for B5 |
| **B5** | Part 1: readers, guard, retrieval and workflow compared with scripted customers. Then BL-3. BL-2 waits for customers that pass BL-1 | All arms reported, whatever the result | part 1 done 2026-12-24, all arms reported ([`B5_RESULTS.md`](B5_RESULTS.md)). BL-3 (another shop, other rules) done 2026-12-25, all arms reported ([`BL3_RESULTS.md`](BL3_RESULTS.md)). Follow-up BL-3b (only the example in the prompt changes, D10) done 2026-12-25 ([`BL3B_RESULTS.md`](BL3B_RESULTS.md)). API arm only if approved (D5). New adapters only if the fine-tuning rule is lifted |
| **B6** | ComputeMesh, Sandbox and Chronos connections; several machines on one database | A real worker is killed mid-episode, the task finishes, and there is no duplicate effect | done 2026-12-25 **on one machine**, as a self-test, with scripted workers ([`B6_RESULTS.md`](B6_RESULTS.md)). Several real machines stay open |
| **B6b** | A notebook that keeps a model's answers before they are acted upon; models as workers under real failures | A model worker is killed, the ticket goes on, and nothing is carried out twice | done 2026-12-26 **on one machine**, as a self-test ([`B6B_RESULTS.md`](B6B_RESULTS.md)). A failure on the cluster **after** an effect did not occur and stays open |
| **B6c** | Failures aimed at the moment after an effect; machines that lose their network | [`B6C_REGISTRATION.md`](../../../experiments/business_lab/B6C_REGISTRATION.md), A1 to A6 and B1 to B3 | **done 2026-12-27**, all criteria hold ([`B6C_RESULTS.md`](B6C_RESULTS.md)); 0 repeats in the 40 takeovers where one was possible; M4 does not exist for `flow` |
| **B7** | Several companies and industries; company mode with ≥ 5 seeds | At least one company written by a person who has not seen the systems | that person; faster hardware |
| **B8** | Comparison with consented real data | A19 done; differences between lab and real results reported, favorable or not | A19 |

## B1 in steps

1. Event log, clock, keyed randomness, replay.
2. Catalog, customers, orders, payments, stock, ledger, with invariants.
3. Policies with dates; return, exchange and reorder; permissions; approvals.
4. Scripted background for 90 days.
5. Evaluator, written from the policy text without using the engine's rules.
6. Baselines, planted bugs, property tests, golden fixtures.

Other support work, warehouse, procurement and accounting tasks follow B5, one role at a
time. In B1 they exist only as scripted state changes.

## Stopping points

- **BL-0 fails:** fix the engine. No model runs.
- **BL-1 fails in all languages:** small models cannot play customers here. Options are a
  larger or paid model, or people. The lab then remains useful for crash and permission
  tests, which need no language model.
- **Every model arm is near `NULL`:** report that these models cannot do the work through
  tools. Do not simplify scenarios until they pass.
- **Rankings flip with the customer model:** publish that as the result. No arm is
  recommended.

## Value that does not depend on language realism

B1 and BL-4 test permissions, accounting and recovery with scripted actors. Those results do
not rest on how lifelike the customers are, so they come first.

## Naming

"Noetform Business Lab" is a working name. Whether it becomes part of Rehearsal or Studio is
the owner's product decision.

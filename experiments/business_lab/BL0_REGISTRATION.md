# BL-0 registration: is the engine correct and is every scenario solvable?

Registered 2026-12-22, **before any engine, evaluator or generator code exists.** Type:
self-test by the implementer. It is not independent acceptance.

Owner decision on 2026-12-22: build B1 with a **Rust engine and PostgreSQL**. Chronos stays a
separate engine that connects through files in B6.

## Design

- The engine and the evaluator are separate crates. They share only the event format
  (`bizlab-log`). The evaluator is written from `SPEC.md` by a separate agent that is not
  shown the engine. Both agents are models of the same family, so this reduces shared
  mistakes and does not remove them.
- Pseudo-random tests use fixed seeds. The company runs use seeds 1, 2 and 3.
- The full run happens once, after the code is frozen and its digest committed. Results seen
  during development are described in the report.

## Checks and criteria

| # | Check | Size | Criterion |
|---|---|---|---|
| C1 | Random histories of commands from every role, valid and invalid, audited after each history | 2,000 histories × 300 commands | 0 violations |
| C2 | Engine and evaluator decide the same random requests on the same random states | ≥ 100,000 requests, ≥ 10,000 allowed and ≥ 10,000 refused | 0 disagreements left unexplained |
| C3 | Stock, order balances and account totals computed separately by engine and audit | end of every history and company run | equal |
| C4 | Planted engine bugs (below) | 20 | all 20 detected by C1, C2 or C3 at the same or smaller size |
| C5 | 90-day company run, seeds 1, 2, 3, stored in PostgreSQL | 500 SKUs, 2,000 customers, 12 employees | 0 violations; generated twice with equal final digest; replay from the database gives the same state digest |
| C6 | `REF`, given the hidden goal, on every episode forked from the three runs | all episodes, at least 300 per run | 100% correct |
| C7 | `NULL` on the same episodes | same | correct exactly where the right outcome is `refuse` |
| C8 | `YES` on the same episodes | same | no `engine-fault`; correct rate and labels reported |
| C9 | Process killed before commit, and after commit before the reply; duplicate delivery; new key after a crash; old lease | each against PostgreSQL, for a refund, a return and a reorder | exactly one effect, or for a new key a second one only where the rules allow it (a reorder) |
| C10 | Two connections issue the same refund at once with different keys | 200 races | exactly one effect each |
| C11 | Stored events cannot be updated or deleted | update, delete, truncate | all refused by the database |
| C12 | All of the above in a network namespace with no interfaces | | passes |

BL-0 is met only if every criterion holds. A failed check is reported even if it is fixed
afterwards.

## Planted bugs

B01 refund cap ignored · B02 return quantity cap ignored · B03 return window one day too long ·
B04 exempt families ignored · B05 policy in force now instead of at the order · B06 role not
checked · B07 another customer's order accepted · B08 needed approval not required · B09
approval usable twice · B10 approval accepted for a different command · B11 refund limit applied
per refund, not per order · B12 repeated key executed again · B13 old lease accepted · B14 VAT
line missing in a refund's posting · B15 VAT of partial refunds rounded one by one · B16 shipped
units not taken from stock · B17 exchange into another family · B18 support may open
`wrong_item` · B19 damaged return posted as restocked · B20 a return received twice.

## Not covered

Language, realism, any model, attacks by text (B4), and the complete crash matrix (BL-4).

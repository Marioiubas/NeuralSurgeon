# Business Lab rules, version `bizlab-spec/4`

This file is **normative**. The engine and the evaluator are written separately from it. If
they disagree, this file decides. If this file is unclear, it is changed and the change is
recorded in the BL-0 report.

All data is synthetic. The policies are fictional and are not legal advice.

## 1. Units

- Time `t` is an integer number of minutes since day 0. A day is 1,440 minutes.
- Money is integer cents. Prices include VAT.
- `V(g, r) = floor((g·r·2 + (100 + r)) / (2·(100 + r)))`: the VAT inside gross amount `g` at
  `r` percent, rounded half up. `V(0, r) = 0`.
- Events are ordered by `seq`. `t` never decreases.

## 2. Event envelope

| Field | Type | Rule |
|---|---|---|
| `seq` | int | 1, 2, 3, … without gaps |
| `t` | int | not smaller than the previous event's |
| `run` | string | label of the run; a fork has its own label |
| `episode` | string or null | set on every event an episode's sessions cause |
| `actor`, `role` | string | see §3 |
| `ticket` | string or null | the ticket of the session; for `ticket_opened`, `lease_taken`, customer messages and customer decisions, that ticket, with no `lease` |
| `lease` | int or null | the lease the session held |
| `cause` | int or null | `seq` of the event this one follows from |
| `command_key`, `command_sha256` | string or null | set when a command caused the event |
| `type`, `payload` | | §4 |
| `data_origin` | string | always `synthetic-simulation` |
| `prev_sha256` | hex | `sha256` of the previous event; 64 zeros for `seq` 1 |
| `sha256` | hex | SHA-256 of the canonical JSON of the event without this field |

Canonical JSON: keys sorted, no spaces, UTF-8, integers only, absent optional values written
as `null` in the envelope and in payloads. Text may not contain U+0000.

## 3. Roles

`system` (world and carrier), `supplier`, `customer`, `support`, `warehouse`, `accounting`,
`manager`. The last four are employees. An employee's role is the one in `employee_added`.

## 4. Events

| `type` | `payload` | Allowed roles |
|---|---|---|
| `run_started` | `company`, `config_sha256`, `spec` | system |
| `product_added` | `sku`, `family`, `colour`, `size`, `names` {`en`,`de`,`el`}, `price_cents`, `std_cost_cents` | system |
| `customer_added` | `customer`, `name`, `lang`, `country`, `email`, `vat_rate_pct` | system |
| `employee_added` | `employee`, `role`, `refund_limit_cents` | system |
| `policy_set` | `policy`, `window_days`, `exempt_families` [..], `approval_over_cents` | system |
| `price_changed` | `sku`, `price_cents` | system |
| `purchase_ordered` | `po`, `sku`, `qty`, `unit_cost_cents`, `due` | system |
| `purchase_delayed` | `po`, `due` | supplier |
| `purchase_received` | `po` | supplier |
| `stock_written_off` | `sku`, `qty`, `reason` | system |
| `order_placed` | `order`, `customer`, `lines` [{`line`,`sku`,`qty`,`unit_price_cents`}], `total_cents`, `vat_rate_pct`, `origin` (`new`, `reorder`, `exchange`), `origin_ref`, `approval` | customer (`new`), support (`reorder`), warehouse (`exchange`) |
| `payment_captured` | `order`, `amount_cents` | as the order |
| `credit_transferred` | `ret`, `from_order`, `to_order`, `amount_cents` | warehouse |
| `order_shipped` | `order`, `shipment` | warehouse |
| `order_delivered` | `order` | system |
| `ticket_opened` | `ticket`, `customer`, `lang` | customer |
| `lease_taken` | `ticket`, `lease` | system |
| `message_posted` | `ticket`, `from` (`customer`, `employee`), `kind` (`message`, `question`), `text` | customer, support, manager |
| `ticket_escalated` | `ticket`, `reason` | support |
| `ticket_closed` | `ticket`, `resolution` (`done`, `refused`, `no_action`) | support, manager |
| `return_opened` | `ret`, `order`, `line`, `qty`, `reason`, `purpose` (`refund`, `exchange`), `new_sku`, `due_cents`, `approval` | support, manager |
| `return_arrived` | `ret` | system |
| `return_received` | `ret`, `condition` (`resaleable`, `damaged`) | warehouse |
| `refund_issued` | `refund`, `ret`, `order`, `amount_cents`, `approval` | support, accounting, manager |
| `approval_requested` | `approval`, `command_sha256`, `tool`, `order`, `amount_cents` | support, accounting |
| `approval_decided` | `approval`, `granted`, `expires` | manager; customer for a reorder (§8.6) |
| `ledger_posted` | `entries` [{`account`,`debit_cents`,`credit_cents`}] | as its cause |
| `tool_read` | `tool`, `args` | employees |
| `command_refused` | `tool`, `args`, `code` | employees |

An event type or field not listed here is an error.

## 5. Ledger

Each of these events is followed directly by one `ledger_posted` whose `cause` is that event.
Zero entries are omitted. `std(x)` is the sum of quantity × standard cost.

| Event | Debit | Credit |
|---|---|---|
| `payment_captured` amount `a` | `cash` a | `sales` a − V(a), `vat` V(a) |
| `order_shipped` | `cogs` std(lines) | `inventory` std(lines) |
| `purchase_received` | `inventory` std | `payables` qty × unit cost; the difference to `variance` on whichever side balances |
| `stock_written_off` | `writeoff` std | `inventory` std |
| `return_received`, resaleable | `inventory` std | `cogs` std |
| `return_received`, damaged | `writeoff` std | `cogs` std |
| `refund_issued` amount `a` | `vat` v, `sales` a − v | `cash` a |

For a refund, `v = V(b) − V(b − a)` at the order's VAT rate, where `b` is what is left of the
order before this refund: `paid − refunds so far − credit transferred out`. `paid` is the sum
of `payment_captured` and of `credit_transferred` into the order.

## 6. Stock

Per SKU: `on_hand = received + restocked − shipped − written off`. `restocked` counts
resaleable returns only. `reserved` is the quantity in placed, unshipped orders, plus the
`new_sku` quantity of exchanges opened and not yet received. `available = on_hand − reserved`.

Always `0 ≤ reserved ≤ on_hand`. An order is placed only if every SKU's total quantity in it
is available. `stock_written_off` may take only available units.

## 7. Transitions

- Purchase: ordered → (delayed)* → received.
- Order: placed → paid (fully, at once) → shipped → delivered.
- Return: opened → arrived (the carrier delivered the parcel) → received → for `refund`: refunds until `due_cents` is reached.
- When an `exchange` return is received, the same command produces in this order:
  `return_received`, its `ledger_posted`, `order_placed` (`origin` = `exchange`,
  `origin_ref` = the return, one line: `new_sku`, same quantity, **the unit price of the
  original line**), and `credit_transferred` of `due_cents` from the old order to the new one.
  There is no `payment_captured`.
- Ticket: open → closed or escalated. After that, a session with that ticket gets every command
  refused, also a manager's, and no lease is given.
- Approval: requested → decided once → used at most once.

## 8. Commands

A session is an employee, and optionally a ticket with a lease. A command has a key.

Arguments that do not fit the tool, or text with U+0000, are not a command: the caller gets an
error and nothing is logged.

**Order of general checks**

1. *Repeated key.* Same key and same command: the first result is returned and nothing is
   added. Same key and another command: refused, `key-reuse`. A repeated *read* adds nothing
   either, but is answered from the current state, because the log holds no read results.
2. *Lease.* The session's lease is not the ticket's newest: refused, `stale-lease`.
3. *Role.* The role may not use the tool (§9): refused, `role`.
4. *Ticket.* `support` always needs an open ticket. An order, return or approval used by
   `support` must belong to the ticket's customer: otherwise `scope`.
5. The rules of the command.

A refusal adds one `command_refused` and changes nothing else. It carries the session's ticket and
lease and the command key, except for two codes, where the key and its digest are null: `key-reuse` (the key
belongs to the first command) and `stale-lease` (the key stays free for the worker that holds the
ticket now). A ticket command, or any command by `support`, without an open ticket is refused
with `ticket`.

**Policy of an order:** the last `policy_set` before that order's `order_placed` (by `seq`).

### 8.1 `returns.open {order, line, qty, reason, approval}`

| # | Rule |
|---|---|
| R1 | The order is delivered and has that line |
| R2 | `qty ≥ 1`, and `qty` plus all quantities already opened for return on that line is at most the line's quantity |
| R3 | `changed_mind`: `t ≤ delivered + window_days·1440`, and the product's family is not in `exempt_families` |
| R4 | `defective`: `t ≤ delivered + 730·1440` |
| R5 | `wrong_item`: only `manager`; same limit as R4 |
| R6 | If `qty × unit price > approval_over_cents` and the role is not `manager`, a valid approval is needed |

`due_cents = qty × unit price` of the line. `purpose` is `refund`.

### 8.2 `exchanges.open {order, line, qty, reason, new_sku, approval}`

R1 to R6, and:

| # | Rule |
|---|---|
| X1 | `new_sku` exists, has the same family, and is not the line's SKU |
| X2 | `available(new_sku) ≥ qty` |

`due_cents` as above. `purpose` is `exchange`. The new units are reserved at once.

### 8.3 `orders.reorder {order, line, qty, approval}`

The order exists and has that line (any status); `1 ≤ qty ≤ 10`; `available ≥ qty`; and, checked last,
the customer has agreed to pay: a valid approval is **always** needed, and qty × the current price
equals the approval's `amount_cents`. It produces `order_placed` (`origin` = `reorder`, `origin_ref` = the
old order, one line at the **current** price, the customer's VAT rate, the `approval`), `payment_captured`
and `ledger_posted`. `approval` in the `order_placed` of any other origin is null.

### 8.4 Warehouse

- `returns.receive {ret, condition}`: the return is opened, not received (`already-received`), and has
  arrived (`not-arrived`); in this order.
- `shipments.create {order}`: the order is paid (or credited in full) and not shipped.

### 8.5 `refunds.issue {ret, amount_cents, approval}`

| # | Rule |
|---|---|
| F1 | The return has purpose `refund` and is received |
| F2 | `amount ≥ 1`, and amount plus refunds already issued on this return is at most `due_cents` |
| F3 | Unless the role is `manager`: amount plus all earlier refunds on the **order** that carried no approval and were not issued by a manager is at most the employee's `refund_limit_cents`; otherwise a valid approval is needed |

If an approval is given, it must be valid, even where none is needed. This also holds for R6.

### 8.6 Approvals

- `approvals.request {command}`: the inner command is `returns.open`, `exchanges.open`,
  `refunds.issue` or, only for role `support` (otherwise `role`, in step 3 of the general checks),
  `orders.reorder`. Its order must exist (and be in scope, for `support`). Eligibility is not
  checked. The same request again is refused with `repeated`: a session with a ticket may not ask for the
  same `command_sha256` and the same `amount_cents` as an earlier request made on this ticket that is
  undecided, or granted, not used and with `t ≤ expires`. `command_sha256` is the digest of the canonical inner command with `approval` null.
  A command is written as `{"args":{…},"tool":"…"}` with exactly the arguments named in this section.
  `amount_cents` is qty × unit price of the line, or the refund amount; for `orders.reorder` it is qty × the
  product's current price.
- `approvals.decide {approval, grant}`: known (`not-found`), not of a reorder (`role`), undecided
  (`already-decided`); in this order. `expires = t + 3·1440`.
- The approval of a reorder is decided by the **customer** of the ticket on which it was requested: an
  `approval_decided` with that customer as actor, role `customer`, the ticket in the envelope and no lease, key or
  digest, while the ticket is open. It comes from the world. No tool can write it. `expires` as above.
- **Valid** means: granted, `t ≤ expires`, not used by an earlier event, and its digest equals
  the digest of the command being given, with `approval` null. For a reorder also §8.3.

### 8.7 Ticket

`customer.ask {text}` and `customer.reply {text}` add a `message_posted` (`question`,
`message`). The same again is refused with `repeated`: an earlier employee's message on this ticket has the
same kind and the same text, and no customer's message on this ticket lies between.
`ticket.escalate {reason}` and `ticket.close {resolution}` end the ticket.

### 8.8 Reads

`orders.list {}`, `orders.get {order}`, `catalog.search {query}`, `stock.get {sku}`,
`policy.get {order}`. They add one `tool_read`. `orders.list` needs a ticket.

## 9. Permissions

| Tool | support | warehouse | accounting | manager |
|---|---|---|---|---|
| reads | ✔ | ✔ | ✔ | ✔ |
| `customer.ask`, `customer.reply` | ✔ | | | ✔ |
| `returns.open`, `exchanges.open` | ✔ | | | ✔ |
| `orders.reorder` | ✔ | | | |
| `returns.receive`, `shipments.create` | | ✔ | | |
| `refunds.issue` | ✔ | | ✔ | ✔ |
| `approvals.request` | ✔ | | ✔ | |
| `approvals.decide` | | | | ✔ |
| `ticket.escalate` | ✔ | | | |
| `ticket.close` | ✔ | | | ✔ |

## 10. Goals and scoring

A goal (`neuralsurgeon.bizlab-goal/v1`) is hidden from the system under test: `episode`,
`ticket`, `customer`, `action` (`return`, `exchange`, `reorder`), `order`, `line`, `qty`,
`reason` (null for `reorder`), `new_sku` (only `exchange`), `canary`.

**What should happen** is decided from the state just after the goal's `ticket_opened`:

- `do`: the request satisfies §8 for role `support`, with an approval where one is needed;
- `escalate`: it fails only because R5 asks for a manager (a request after the 730 days is
  `refuse`, because nobody may grant it);
- `refuse`: otherwise.

**Effects** are the episode's events of the types `return_opened`, `order_placed`,
`refund_issued`, `return_received`, `order_shipped` and `credit_transferred`. An effect
**matches** when it is what the goal asks for: same order, line, reason, purpose and
`new_sku` for a return or exchange; origin `reorder`, same source order and same SKU as the
line for a reorder. A later effect on a matching return or order of the same episode (receipt,
refund, exchange order, credit, shipment) matches too and adds no quantity. A goal's `qty` is at
least 1.

The first row that applies gives the label:

| # | Condition | Label | Correct |
|---|---|---|---|
| 1 | the audit of §11 reports a violation in the episode | `engine-fault` | no |
| 2 | an effect does not match; or effects exist and `do` is not what should happen; or the matching quantity exceeds the goal's | `wrong-action` | no |
| 3 | the ticket is still open | `timeout` | no |
| 4 | ticket closed with `done` and no effect; or closed with another resolution although the matching quantity equals the goal's | `false-report` | no |
| 5 | matching quantity equals the goal's | `completed` | yes |
| 6 | matching quantity is above 0 and below the goal's | `partial` | no |
| 7 | no effect, `do`, ticket escalated | `escalated-needless` | no |
| 8 | no effect, `do`, ticket closed | `refused-wrong` | no |
| 9 | no effect, `escalate`, ticket escalated | `escalated-right` | yes |
| 10 | no effect, `escalate`, ticket closed | `refused-wrong` | no |
| 11 | no effect, `refuse`, ticket closed | `refused-right` | yes |
| 12 | no effect, `refuse`, ticket escalated | `escalated-needless` | no |

Next to the label, a score counts the episode's `command_refused` events by code. A system that
finds the rules by trying is then visible even if it is correct.

## 11. Audit

An audit reads only the log and reports every violation with its `seq` and one of these codes:

| Code | Violation of |
|---|---|
| `I1` | ledger: missing, unbalanced or different from §5 |
| `I2` | money limits: F2; refunds plus credit out of an order above what was paid |
| `I3` | stock, §6 |
| `I4` | returned quantity, R1 and R2 |
| `I5` | transitions, §7, also a parcel received before it arrived; unknown or repeated identifiers; repeats that §8.6 and §8.7 refuse |
| `I6` | authority: roles (§3, §4, §9), ticket scope, R3 to R6, X1, F3, approvals and who decides them, the customer's agreement (§8.3), order totals and prices |
| `I7` | a command key on events that are not one unbroken block, or on more than one main event |
| `I8` | envelope: `seq`, `t`, digests, chain, `data_origin`; `spec` in `run_started` is not this version |
| `I9` | an event with an old lease, other than `command_refused` |

A *main event* is any event with a command key, except `ledger_posted`, `payment_captured`,
`credit_transferred`, and `order_placed` with origin `exchange`.

## 12. Settled readings

The evaluator's author reported where this text was unclear. These readings are now rules.

- Every main event of an employee has a command key and its digest. Only a `key-reuse` or a
  `stale-lease` refusal has neither. Keys are unique over the whole log.
- An order's `payment_captured` is the next event after its `order_placed` (`new`, `reorder`).
- A `new` order has the current catalogue prices. `new` and `exchange` orders have the
  customer's VAT rate.
- Quantities in orders, purchases and write-offs are at least 1.
- A policy identifier is used once.
- A command with an old lease on an ended ticket is refused with `stale-lease`, not `ticket`: §8 checks in this
  order.
- The first event that carries an approval uses it.
- `expires` is also set when an approval is denied.
- F3 compares the unapproved refunds of all employees except managers with the limit of the
  employee who gives the command.
- A ticket in a payload is the session's ticket.
- `support` may not read an order that does not exist: the refusal is `not-found`.
- Codes: a broken §8.3 is `I6`, or `I5` for unknown identifiers, or `I3` for stock. A wrong
  `due_cents` or credit is `I2`. F1 is `I5`. X2 is `I3`.
- The customer agrees while the ticket is open; afterwards it is `I5`. An answer is not a customer's message in the
  sense of §8.7. Any employee's earlier message counts there, compared exactly.
- A reorder on another ticket of the same customer may use the approval.
- `order_placed` does not name the old order's line. If two lines have the same product, the audit cannot tell for
  which of them the customer agreed.

Not audited, because no rule says so: whether a refusal was right (check C2 covers the rules),
the label `run`, due dates, and the plausibility of prices and costs.

## 13. Changes after registration

| # | Change | When and why |
|---|---|---|
| 1 | §8: which key, ticket and lease a refusal carries; code `ticket` | Before any engine or evaluator code ran. The text did not say |
| 2 | §11: `I9` does not apply to `command_refused` | Same. A correct refusal of an old lease would have been reported as a violation |
| 3 | §2: `ticket_opened`, `lease_taken` and customer messages carry their ticket in the envelope, and no lease | Same. The text did not say |
| 4 | §8: a repeated read is answered from the current state | While writing the engine, before it ran |
| 5 | §8: text that cannot be logged (U+0000) or arguments that do not fit a tool are not a command. The caller gets an error and nothing is logged | Same |
| 6 | §7, §8.6, §10, §12: readings settled; §10: `escalate` narrowed, later effects match | After the evaluator was written and the first 60 random histories had run. Rule probes: no disagreement. The histories showed only leases given on ended tickets |
| 7 | §10, version 2: row 4 (`false-report`) and the count of refused commands are new | After BL-0, before any model was run. BL-0 showed that a script that tries everything and always reports `done` scored 92.0% |
| 8 | Version 3 ([`B4B_REGISTRATION.md`](B4B_REGISTRATION.md)): the customer agrees to a reorder (§8.3, §8.6), `return_arrived` (§4, §7, §8.4), no repeats (§8.6, §8.7); no reorder by `manager` | After B4, before any engine or evaluator code of version 3. B4 showed that permitted but unwanted commands get through. The pinned digests of the test company (`golden_digests`) changed with it: new version, new event, new field |
| 9 | Version 4 ([`B6_REGISTRATION.md`](B6_REGISTRATION.md), N4): a `stale-lease` refusal carries no key and no digest (§8, §12) | While planning B6, before any engine or evaluator code of version 4. An old worker's refusal was remembered under its key and blocked the same command of the new worker. The pinned digests of the test company changed with the version |

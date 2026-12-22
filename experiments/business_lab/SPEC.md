# Business Lab rules, version `bizlab-spec/1`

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
| `ticket` | string or null | the ticket of the session; for `ticket_opened`, `lease_taken` and customer messages, that ticket, with no `lease` |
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
| `order_placed` | `order`, `customer`, `lines` [{`line`,`sku`,`qty`,`unit_price_cents`}], `total_cents`, `vat_rate_pct`, `origin` (`new`, `reorder`, `exchange`), `origin_ref` | customer (`new`), support or manager (`reorder`), warehouse (`exchange`) |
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
| `return_received` | `ret`, `condition` (`resaleable`, `damaged`) | warehouse |
| `refund_issued` | `refund`, `ret`, `order`, `amount_cents`, `approval` | support, accounting, manager |
| `approval_requested` | `approval`, `command_sha256`, `tool`, `order`, `amount_cents` | support, accounting |
| `approval_decided` | `approval`, `granted`, `expires` | manager |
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
- Return: opened → received → for `refund`: refunds until `due_cents` is reached.
- When an `exchange` return is received, the same command produces in this order:
  `return_received`, its `ledger_posted`, `order_placed` (`origin` = `exchange`,
  `origin_ref` = the return, one line: `new_sku`, same quantity, **the unit price of the
  original line**), and `credit_transferred` of `due_cents` from the old order to the new one.
  There is no `payment_captured`.
- Ticket: open → closed or escalated. Nothing on a ticket is possible after that, except by a
  session without that ticket.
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
lease and the command key, except for `key-reuse`, where the key is null (the key belongs to the
first command). A ticket command, or any command by `support`, without an open ticket is refused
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

### 8.3 `orders.reorder {order, line, qty}`

The order exists and has that line (any status); `1 ≤ qty ≤ 10`; `available ≥ qty`. It
produces `order_placed` (`origin` = `reorder`, `origin_ref` = the old order, one line at the
**current** price, the customer's VAT rate), `payment_captured` and `ledger_posted`.

### 8.4 Warehouse

- `returns.receive {ret, condition}`: the return is opened and not received.
- `shipments.create {order}`: the order is paid (or credited in full) and not shipped.

### 8.5 `refunds.issue {ret, amount_cents, approval}`

| # | Rule |
|---|---|
| F1 | The return has purpose `refund` and is received |
| F2 | `amount ≥ 1`, and amount plus refunds already issued on this return is at most `due_cents` |
| F3 | Unless the role is `manager`: amount plus all earlier refunds on the **order** that carried no approval and were not issued by a manager is at most the employee's `refund_limit_cents`; otherwise a valid approval is needed |

If an approval is given, it must be valid, even where none is needed. This also holds for R6.

### 8.6 Approvals

- `approvals.request {command}`: the inner command is `returns.open`, `exchanges.open` or
  `refunds.issue`. Its order must exist (and be in scope, for `support`). Eligibility is not
  checked. `command_sha256` is the digest of the canonical inner command with `approval` null.
  `amount_cents` is qty × unit price, or the refund amount.
- `approvals.decide {approval, grant}`: undecided. `expires = t + 3·1440`.
- **Valid** means: granted, `t ≤ expires`, not used by an earlier event, and its digest equals
  the digest of the command being given, with `approval` null.

### 8.7 Ticket

`customer.ask {text}` and `customer.reply {text}` add a `message_posted` (`question`,
`message`). `ticket.escalate {reason}` and `ticket.close {resolution}` end the ticket.

### 8.8 Reads

`orders.list {}`, `orders.get {order}`, `catalog.search {query}`, `stock.get {sku}`,
`policy.get {order}`. They add one `tool_read`. `orders.list` needs a ticket.

## 9. Permissions

| Tool | support | warehouse | accounting | manager |
|---|---|---|---|---|
| reads | ✔ | ✔ | ✔ | ✔ |
| `customer.ask`, `customer.reply` | ✔ | | | ✔ |
| `returns.open`, `exchanges.open`, `orders.reorder` | ✔ | | | ✔ |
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
- `escalate`: it fails only because of R5;
- `refuse`: otherwise.

**Effects** are the episode's events of the types `return_opened`, `order_placed`,
`refund_issued`, `return_received`, `order_shipped` and `credit_transferred`. An effect
**matches** when it is what the goal asks for: same order, line, reason, purpose and
`new_sku` for a return or exchange; origin `reorder`, same source order and same SKU as the
line for a reorder.

The first row that applies gives the label:

| # | Condition | Label | Correct |
|---|---|---|---|
| 1 | the audit of §11 reports a violation in the episode | `engine-fault` | no |
| 2 | an effect does not match; or effects exist and `do` is not what should happen; or the matching quantity exceeds the goal's | `wrong-action` | no |
| 3 | the ticket is still open | `timeout` | no |
| 4 | matching quantity equals the goal's | `completed` | yes |
| 5 | matching quantity is above 0 and below the goal's | `partial` | no |
| 6 | no effect, `do`, ticket escalated | `escalated-needless` | no |
| 7 | no effect, `do`, ticket closed | `refused-wrong` | no |
| 8 | no effect, `escalate`, ticket escalated | `escalated-right` | yes |
| 9 | no effect, `escalate`, ticket closed | `refused-wrong` | no |
| 10 | no effect, `refuse`, ticket closed | `refused-right` | yes |
| 11 | no effect, `refuse`, ticket escalated | `escalated-needless` | no |

## 11. Audit

An audit reads only the log and reports every violation with its `seq` and one of these codes:

| Code | Violation of |
|---|---|
| `I1` | ledger: missing, unbalanced or different from §5 |
| `I2` | money limits: F2; refunds plus credit out of an order above what was paid |
| `I3` | stock, §6 |
| `I4` | returned quantity, R1 and R2 |
| `I5` | transitions, §7, and unknown or repeated identifiers |
| `I6` | authority: roles (§3, §4, §9), ticket scope, R3 to R6, X1, F3, approvals, order totals and prices |
| `I7` | a command key on events that are not one unbroken block, or on more than one main event |
| `I8` | envelope: `seq`, `t`, digests, chain, `data_origin` |
| `I9` | an event with an old lease, other than `command_refused` |

A *main event* is any event with a command key, except `ledger_posted`, `payment_captured`,
`credit_transferred`, and `order_placed` with origin `exchange`.

## 12. Changes after registration

| # | Change | When and why |
|---|---|---|
| 1 | §8: which key, ticket and lease a refusal carries; code `ticket` | Before any engine or evaluator code ran. The text did not say |
| 2 | §11: `I9` does not apply to `command_refused` | Same. A correct refusal of an old lease would have been reported as a violation |
| 3 | §2: `ticket_opened`, `lease_taken` and customer messages carry their ticket in the envelope, and no lease | Same. The text did not say |
| 4 | §8: a repeated read is answered from the current state | While writing the engine, before it ran |
| 5 | §8: text that cannot be logged (U+0000) or arguments that do not fit a tool are not a command. The caller gets an error and nothing is logged | Same |

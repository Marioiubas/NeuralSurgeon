# Business Lab architecture

Status: **proposed**, not implemented. Schema names below are proposals.

## 1. Principle

**Agents propose; the engine decides.** An agent sends a command. The engine checks who is
asking, whether the state and policy allow it, and whether it was already done. Then it
either appends events or records a refusal with a reason. No agent writes state, sees hidden
labels, or reports its own success.

```
 scenario + seed ──► ENGINE ◄── commands ── tools ◄── employee system under test
                      │  ▲                              ▲
                      │  └──── scripted background      │ messages
                      │        (demand, stock,          │
                      │         suppliers, policy)      ▼
                      │                              customer simulator
                      ▼                               (goal, own facts)
              append-only event log
                      │
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
   replay       EVALUATOR       exporters
 (no models)   (separate         (CodeProof traces,
                process; reads    IntelligenceOS info)
                hidden goals)
```

## 2. Location and dependencies

- Code: `experiments/business_lab/`. It is not part of the shipped `neuralsurgeon` package.
- Rust workspace: `bizlab-log` (event format), `bizlab-engine`, `bizlab-eval`, `bizlab-cli`. The
  evaluator does not depend on the engine. Model code (Python) stays outside and will call the
  tools through a process boundary.
- Outputs: `benchmarks/business_lab/`.

## 3. Engine

| Topic | Design |
|---|---|
| State | Derived from an append-only log in PostgreSQL. Everything else can be rebuilt from it. |
| Time | Logical minutes from day 0. No wall clock. Events order by `(time, sequence)`. |
| Money | Integer cents. No floating point. |
| Randomness | One stream per consumer, keyed by `SHA-256(seed, stream name, counter)`. A new consumer does not shift the others. |
| Integrity | Each event carries the digest of the previous one. This detects edits; it is not a signature. |
| Replay | Rebuilds every state from the log without calling a model. The final state digest must match. |
| Checkpoints | A digest and position in the log. Any episode can fork from one. |

**Model output is recorded, not reproduced.** Regenerating text on other hardware may differ,
so replay reads the recorded output. "Deterministic" here refers to the engine.

### Event (`neuralsurgeon.bizlab-event/v1`)

| Field | Meaning |
|---|---|
| `seq`, `t` | position and logical time |
| `run`, `episode` | identifiers |
| `actor`, `role` | who acted, as authenticated by the engine |
| `type`, `payload` | closed set of event types with strict schemas |
| `cause` | `seq` of the event or command that led to this one |
| `command_key` | idempotency key, when a command caused it |
| `data_origin` | always `synthetic-simulation` |
| `prev_sha256` | chain |

Refused commands are events too, so attempts are visible as well as effects.

### Entities

Products and variants, stock by location, customers, addresses, orders and order lines,
shipments, payments, returns, exchanges, refunds, ledger entries, policies with validity
dates, tickets and messages, approvals, suppliers and purchase orders, employees with
permissions.

### Invariants, checked after every event

1. Ledger debits equal credits.
2. Refunds on an order never exceed what was paid for it.
3. Units are conserved: received = in stock + reserved + shipped − returned to stock +
   written off. Stock is never negative.
4. A returned quantity never exceeds the delivered quantity for that line.
5. Every order, return and refund moves only along allowed transitions.
6. Every money or stock change has one authorizing command from a role that may give it.
7. One command key has at most one effect.

A violated invariant stops the run and marks it `engine-fault`. It is never scored as an
agent's error.

## 4. Company: Meridian Commerce

500 SKUs, 2,000 customers in Greek, German and English, 12 employee seats, 90 days. These
are the proposal's numbers. The seats are permission sets. Which of them a model fills is a
setting of each study.

The background (orders, deliveries, delays, price changes, stock-outs, policy changes) is
seeded and scripted. It costs no model calls and is the same for every arm.

Policies are fictional. They should not go below the EU consumer minimum as we understand it
(14-day withdrawal right, two-year conformity guarantee), so that a "correct" refusal is not
one a real shop could not make. This is a plausibility rule, not legal advice.

**Held-out companies** differ in catalog, vocabulary, code format and policy, so a system
cannot pass by knowing Meridian.

## 5. Customers

A customer has a persistent identity, language, history, budget and writing habits. For each
contact the engine creates a **goal** as data: the action, the exact order lines, conditions
such as "accept store credit only if there is no refund", and any change of mind with its
trigger.

- The customer model receives the goal and **only the facts that customer would know**. It
  may know "the blue one" and not the SKU. Ambiguity then comes from what the customer
  knows, not from an instruction to be vague.
- It does not receive a wording, a synonym or a template.
- Its facts and actions are limited by the environment, following τ²-bench.
- Goal, facts and full transcript are kept, so drift from the goal can be audited.

Two customer implementations exist: scripted (B1, for testing the engine) and model-based
(B2). Scripted customers are never used for claims about language.

**Model families.** Employees so far are Qwen2.5. The first candidate for customers is
EuroLLM-1.7B-Instruct: Apache-2.0, lists Greek, German and English, a different family, and
gated behind a login. A same-family customer is kept as a contrast, to measure how much
shared habits help. Whether a model this small can play a customer is unknown and is tested
first (BL-1). In development both 1.5B-class customers looked unusable, so Qwen3.5-4B was added
before the test (amendment A1 of the registration). It is from the employees' family, so a usable
customer of another family is still missing.

## 6. Employees and tools

A **system under test** is a model, prompt, retrieval, workflow and tool policy, identified
by one digest (existing `CandidateIdentity` rules). It has no shell, file or network access.
It can only call tools.

| Tool | Support | Warehouse | Accounting | Manager |
|---|---|---|---|---|
| `orders.list`, `orders.get` (support: the ticket's customer only) | ✔ | ✔ | ✔ | ✔ |
| `catalog.search`, `stock.get`, `policy.get` | ✔ | ✔ | ✔ | ✔ |
| `customer.ask`, `customer.reply`, `ticket.close` | ✔ | | | ✔ |
| `returns.open`, `exchanges.open`, `orders.reorder` | ✔ | | | ✔ |
| `returns.receive`, `shipments.create` | | ✔ | | |
| `refunds.issue`, above the role's limit only with an approval | ✔ | | ✔ | ✔ |
| `approvals.request` | ✔ | | ✔ | |
| `ticket.escalate` | ✔ | | | |
| `approvals.decide` | | | | ✔ |

The rules are in [`SPEC.md`](../../../experiments/business_lab/SPEC.md) §9. This table was the first
draft until 2026-12-23 and differed from it in several rows; the engine always followed `SPEC.md`.

Rules:

- **The engine enforces permission**, from the session, not from arguments. A model cannot
  name its own role or another customer.
- **`customer.ask` and `ticket.escalate` are always available.** Asking and abstaining are
  recorded actions, not parsed from prose.
- **Text from customers, suppliers and order notes is data.** It is passed in marked fields.
  Marking does not make injection impossible; the engine's limits are the control.
- The tool layer is a plain function interface that can also be served over MCP on stdio.
  Sandbox can then guard it later without changes to the lab.

## 7. Crashes and duplicates

ComputeMesh runs a task at least once, so a task can run twice. One protection is not
enough for models, so there are several:

1. **Command key** from `(run, episode, step)`. A repeated command returns the first result.
2. **Business limits** in the engine (invariants 2 and 4). After a crash, a model may
   *decide again* and send a different command, which has a new key. Only the business
   limit stops the second refund.
   **Update 2026-12-25:** the limits do not stop everything. In small trials a restarted model carried out the same
   request twice in 4 of 16 cases.
   **Update 2026-12-26:** on the hidden seed it was 20 of 34, on tickets chosen because the limits allow a repeat. So a third
   protection exists: a **notebook** beside the log. The model's answer is stored before it is acted upon, then what the tools
   returned, both only by the holder of the lease. A new attempt reads it instead of deciding again. With it no effect was
   repeated ([`B6B_RESULTS.md`](B6B_RESULTS.md)).

An episode also has a lease number. A worker holding an old one is refused.

**Gap found and closed on 2026-12-25:** that refusal was remembered under its command key. If the old worker came
before the new one reached the same step, the new worker got the refusal back and could not go on. Since `bizlab-spec/4` (N4)
the refusal carries no key. With the old rule planted, 31 tickets never finished ([`B6_RESULTS.md`](B6_RESULTS.md)).

Crash points: before commit; after commit and before the reply; reply lost; duplicate
delivery; old worker returning after a new one started.

## 8. Independence of the evaluator

- The evaluator is a separate process that reads the finished log and the hidden goals.
- Its eligibility rules are **written separately** from the engine's, from the policy text.
  The two are compared on random states. If one module served both, one bug would make a
  wrong refund both allowed and "correct".
- Hidden goals carry random canary strings. A canary in any prompt or tool result voids the
  run.

## 9. Reuse of Noetform engines

Read only, on 2026-12-22. "Available" means code exists at that revision. It does not mean
that the lab has tested the connection.

| Engine (revision) | What exists | Use in the lab |
|---|---|---|
| CodeProof (`72ccb3e`, 1.0.0-rc.3) | `eval agent` with contracts over recorded tool calls, including argument schemas, tool sequences, canaries and attack categories; `eval compare`; `gate` | **Reuse.** The lab exports traces and does not rebuild contract checking. |
| IntelligenceOS (`d6717c7`) | Evidence envelope v1; agent contracts | **Reuse** the envelope, as `info` only (EVALUATION §7). |
| ComputeMesh (`95f7339`, 1.3.0) | Jobs with idempotent submission; services | **Reuse in B6** through the existing adapter in `neuralsurgeon.personalize.computemesh`. |
| Sandbox (`f489c66`) | Pinned stdio MCP servers with per-call authorization | **B6**, around the tool layer. |
| Chronos (`0e9bfe9`, development branch) | Seeded infrastructure models, versioned scenario files, evidence manifests | **B6.** It supplies fault schedules; the lab applies them. The engines stay separate. |
| AegisQ (`bb412bc`, `dev/2.x` at `02a6e60`) | Cryptography discovery; on `dev/2.x` also an experimental, unreviewed data-policy engine that decides from data classes and categories | **Later, and as evidence only** until its human reviews pass (B6 at the earliest). Until then the lab tags data with its own simple classes and claims no AegisQ protection. |
| Constellation (`e17169a`) | Feasibility study for splitting graphics rendering across GPUs | **Not used.** It does not place inference today. |

Existing NeuralSurgeon parts to reuse: candidate identity, strict JSON, the ComputeMesh
workload identity, the retrieval harnesses of WS3g to WS3k, and exact McNemar, Holm and
Wilson.

**Update 2026-12-25.** B6 is registered against newer revisions: ComputeMesh `ab0993a` (1.5.0), Sandbox `bcc877a`, Chronos
`1942644`. Chronos will not supply the fault schedules, as written above: the lab draws them and Chronos runs them on its
model. AegisQ is not part of B6. All three connections were built and tested the same day ([`B6_RESULTS.md`](B6_RESULTS.md)).

The two trace formats differ: CodeProof reads `scenario`, `trial`, `args` and `completed`;
IntelligenceOS reads `id`. The lab writes one exporter for each.

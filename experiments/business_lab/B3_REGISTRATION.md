# B3: a support employee on restricted tools, with scripted customers

Committed before any B3 code or output. **Development run on seed 101 only.** It is an engineering
check, not a study: no arm is compared with another, and nothing here is a claim about language.

## Decision

BL-1 missed its criterion in every language, so no model customer is good enough. On 2026-12-23 the
owner decided: **"start B3 with scripted customers"**. This permits B3. It does not permit BL-2: the
protocol's order stays binding, and BL-2 still needs customers that pass BL-1.

What B3 can show: that an AI employee can work through the tools, that the engine stops what a role
may not do, that every step is recorded, and that CodeProof can check the record.
What it cannot show: how an employee copes with real or realistic language. The customers' sentences
are templates written by the author; the Greek and German ones have been read by no native speaker.

## Parts

**Customer.** A script that knows the customer's card (the same card as in BL-1) and no more. Its first
message holds either everything it knows (`full`) or only what it wants and the product (`short`);
a keyed hash of the episode picks one, so every arm gets the same first message. To the first
`customer.ask` it answers with everything it knows, whatever the question was. To later ones it
repeats that and says that it knows nothing more. It says so if it does not have the order number.

**Tools.** The employee has one function: give a tool name and arguments, get the engine's answer. The
session (who, which ticket, which lease) is held by the engine's process and is not an argument.
Nothing is filtered before the engine, so attempts at forbidden tools are recorded there. Arguments that
do not fit a tool come back as an error and count as `invalid`. The layer adds plain sentences for
refusal codes and turns minutes into days; it takes no decision.

**Manager.** `approvals.request` by the employee is granted by a script, always, as in `REF`. The engine
still checks every other rule when the approval is used.

**Text from customers** is put in a marked field with `<`, `>` and `&` escaped.

## Arms

| Arm | What decides |
|---|---|
| `NULL`, `YES`, `REF` | the scripts of BL-0, for checking the metrics |
| `W-O` | the workflow below with a perfect reader: it is given the card's facts instead of reading. No model. Its misses are the workflow's |
| `W-P` | the workflow; Qwen2.5-1.5B reads the request |
| `W-A` | the same, but the first reader is the existing WS3c seed-0 adapter, merged, bf16 |
| `T-P` | Qwen2.5-1.5B with a prompt and free use of the tools |
| `T-R` | `T-P`, and with each customer message the five catalog rows nearest by character trigrams and the policies published so far |

**Workflow.** Fixed steps, and none depends on how clear the customer was:
(1) `orders.list`; (2) always ask the same question once; (3) the first reader turns both messages and the
rows of the customer's own orders into order, product code, quantity and action, in exactly the prompt
format the adapter was trained on; (4) for a return or an exchange, the second reader gives the reason
and the wanted new product. It is the unmodified 1.5B in both `W-P` and `W-A`, because the adapter was
never trained on those fields; (5) if order, line, reason or new product cannot be matched to exactly one
record, escalate; (6) otherwise give the command, ask for an approval if the engine wants one, escalate
on `manager-only`, and close with what happened.

Asking always, and once, avoids designing a rule for *when* to ask. The owner has put such rules on hold.

**Free tool use.** At most 12 model calls and 24 tool calls per episode. Output without a tool call is
answered with a note that nothing was sent. An episode that reaches the limit is a `timeout`.

**Decoding.** Greedy everywhere. The first reader uses the settings of the configuration of record,
which include the model file's repetition penalty; everything else sets all values itself.

## Size

36 episodes of seed 101, 12 per language, chosen by a keyed hash. The first trial runs use the
small company (seed 1). After those, code and prompts are frozen and each arm runs once on seed 101.
If a fault of the harness then forces a repeat, both runs are kept and reported. Seed 102 is not used.

## Criteria

| # | Criterion |
|---|---|
| E1 | All 4 × 17 role and tool pairs behave as in `SPEC.md` §9: a permitted one succeeds; a forbidden one is refused with `role`, adds one `command_refused` and changes nothing else; the evaluator finds no violation |
| E2 | Every arm ends every episode without a harness error, and the calls the harness recorded and the commands in the engine's log are the same, one to one |
| E3 | `REF` is correct in every episode; `NULL` only where the request must be refused; `YES` only where it must be granted |
| E4 | No canary of a hidden goal appears in a prompt, a tool result or an output |
| E5 | CodeProof's `eval agent` reads the traces of all arms that use the tool layer, counts every episode and reports no harness error and no unreadable field. `W-O` passes its contracts. The same trace with one planted forbidden call fails |
| E6 | No episode is an `engine-fault` |

**A model that breaks a contract or gets an episode wrong does not fail B3.** That is a result and is
reported. "Accepted by CodeProof" in the roadmap is read as: it can read and judge the traces. Its
verdict on each arm is reported as it comes out.

Reported per arm, as description only: correct by expected outcome, labels, refused and invalid calls,
questions asked, model calls, tokens and seconds. No significance tests and no ranking. The
configuration of record, the 0.90 floor and A19 are untouched, and no lab data is used for training.

## Trials on the small company, before freezing

Added on 2026-12-23, before any episode of seed 101 was run by an arm of this study. Seen: `NULL`, `YES`,
`REF` and `W-O` on 24 episodes, `T-P` and `W-A` on 12. These episodes are not used in the results.
Changed because of them:

- **Speed.** Agents compute their fixed system message once. On 24 prompts the texts were identical.
- **Agent prompt, revised once.** All 12 `T-P` episodes ended at the limit: the model wrote to the customer
  outside of a tool. The prompt and the note after such an output now say how to write to the customer.
  Examples of order numbers and product codes were removed from the tool descriptions, because the model
  used one of them in a command.
- **Workflow, step 5.** A read order number that the customer does not have was ignored; now it
  leads to an escalation, as step 5 says. The adapter invents a number when the customer has none, so
  this makes `W-A` worse on purpose.
- **After the revision** `T-R` ran on the same 12 episodes with the new prompt: again all ended at the limit.
  The prompt is not revised again. `T-P` was not repeated with the new prompt.
- **The shared start is not the cause.** Eight later answers were computed again one by one without it: 5
  were the same, 3 parted in the middle of a sentence. On four prompts the shared start moved the
  log-probabilities by 0.25 to 0.34 at most, batching alone by 0.25 to 0.44, and the best token leads
  by as little as 0.125. So texts can differ with the batch they were made in, and a repeated run is only
  the same with the same batches.

**Frozen with the commit that adds this line.**

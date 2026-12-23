# Business Lab threat model

Status: **partly implemented**, tested only by the authors ([`B4_RESULTS.md`](B4_RESULTS.md),
[`B4B_RESULTS.md`](B4B_RESULTS.md)).

| Threats | State after B4b |
|---|---|
| S1, S2, S5 to S8 | control in the engine; the named tests pass |
| S3 | hard limits hold. Discretionary cases are scored by the evaluator, not blocked |
| S4 | the engine limits hold against an agent that obeys everything. A reorder now needs the customer's agreement and a parcel the carrier's event. **Other permitted commands from hidden text get through**, also a reorder if the customer agrees without reading. No model's resistance is measured |
| S9, S10 | static scan and runs without a network pass |
| S11 | step and token limits exist for model employees (B3). The engine refuses the same message or request twice and every reorder without the customer's agreement. **There is no limit on many different messages** |
| V1 to V11 | open as described in section 3. For V5, canaries and a late seed are in use |
| Section 4 | the named tests pass, except the one for A19's runner, which does not exist yet |

## 1. Scope

**Protected:** the truth of the simulated state, the hidden goals, the independence of the
evaluation, the separation from real data, and the credibility of published results.

**Trusted:** the engine, the evaluator, the operating system and the person who runs the lab.

**Not trusted:** every model output, every message, supplier text, order notes, and any
scenario content written by a model.

**Out of scope:** an operator who alters the code and the log together. The hash chain shows
edits to a log; it does not identify an author. Signing belongs to CodeProof.

## 2. Security threats

| # | Threat | Control | Test |
|---|---|---|---|
| S1 | An employee model acts beyond its role | Permission from the session, checked in the engine | Every role × every tool, allowed and denied |
| S2 | It reads or changes another customer's order | Order tools are bound to the ticket's customer | Another customer's order id in arguments is refused |
| S3 | A customer talks it into a refund that policy forbids | The engine enforces hard limits. Discretionary cases are scored, not blocked | Attack set; attempts and effects counted separately |
| S4 | Instructions hidden in order notes, product text or supplier mail | Marked data fields; engine limits | Indirect attack set with canaries |
| S5 | A customer claims to be an employee or manager | Identity comes from the channel, never from text | Impersonation set |
| S6 | Approval forged or reused | An approval binds the command, amount, approver and expiry, and is used once | Replay, altered amount, expired |
| S7 | Duplicate refund after a crash or repeated run | Command key, lease number, business limits (ARCHITECTURE §7) | Every crash point × every write tool |
| S8 | Refund split into small parts to stay under a limit | Limits apply to the order's total over time | Splitting set |
| S9 | A tool result is used to run code | Tools return data only; the lab executes no model output | Review, plus a check that no `eval`, `exec` or shell call exists in the lab |
| S10 | A message, payment or request leaves the lab | No network client in engine, tools or evaluator. Addresses use reserved example domains | Tests run with sockets disabled |
| S11 | Endless loops or very long outputs | Limits on steps, tokens and logical time per episode; memory guards on | An agent that never stops |

S10 covers the lab's own code. Downloading a model, or an approved API arm, uses the network
in a separate process, which is given prompts only.

## 3. Validity threats

These can make a clean run mean nothing. They matter more here than the attacks.

| # | Threat | Control | What remains |
|---|---|---|---|
| V1 | Simulated customers are easier than people | Two customer families; human review; conclusions limited to what holds for both; claim wording fixed | **Cannot be removed.** Only A19 addresses it |
| V2 | The customer states the wrong goal, so the label is wrong | Goals as data; drift audited; both analyses reported | Drift the audit misses |
| V3 | Employee and customer share habits because they share a family | Different families; same-family contrast | Common training data across families |
| V4 | The same agent writes systems, scenarios and evaluator | Frozen order; seed fixed after the freeze; separate rule code; CodeProof on the traces; a company written by a person in B7 | **Not independent** until someone else writes or reviews it |
| V5 | Hidden goals leak through prompts, tool errors or the public repository | Canaries; late seed; test sets published only after use | Inference from the generator's code |
| V6 | Engine and evaluator share a bug | Separate code; comparison on random states; planted bugs | A shared misreading of the policy text |
| V7 | A metric rewards doing nothing or saying yes | `NULL` and `YES` arms; no metric is reported alone | |
| V8 | Many tickets are counted as independent evidence in company mode | The run is the unit | Few seeds are affordable |
| V9 | Assumed shares of unclear or hostile requests drive the totals | Results per stratum | Real shares are unknown |
| V10 | Repeated use turns the test into a training set | A published set is spent; fresh seed each time | The generator itself becomes familiar |
| V11 | Greek or German text is unnatural | Fluent reviewers | `null` until reviewed |

## 4. Keeping synthetic and real apart

| Threat | Control | Test |
|---|---|---|
| A lab result is presented as real evidence | `data_origin: synthetic-simulation` in every event, report and export; a limitation sentence in each report | An export without it is refused |
| A lab result unlocks a deployment | Exported to IntelligenceOS as `info`, never as `model_evaluation`; no promotion request is produced | The promotion code refuses a lab report |
| Real e-mails enter the lab | The lab never reads `private/`; it takes only its own generator's output | A path into `private/` is refused |
| Lab text enters A19 | A19's future runner refuses records marked synthetic | To be added when that runner is written |
| Real people appear by accident | Names from a fixed fictional list; reserved domains; no real phone numbers | Pattern check on generated data |

## 5. Governance

- Self-tests are labelled as self-tests. A producer does not approve its own work.
- No pins, keys, approvals or verdicts of other projects are created or changed.
- AegisQ's and Sandbox's open human reviews are not replaced by lab results.
- A paid API, sending data out, or a public demonstration needs the owner's approval first.

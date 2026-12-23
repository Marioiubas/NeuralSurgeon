# Employees

Support employees that handle one ticket each, only through the engine's tools (phase B3). The design,
the limits and the criteria are in [`B3_REGISTRATION.md`](../B3_REGISTRATION.md), the results in
[`B3_RESULTS.md`](../../../docs/research/business_lab/B3_RESULTS.md).

Customers here are **scripted**. Their sentences are templates, so nothing measured here says how an
employee handles real language. Everything is synthetic; real customers need real e-mails (A19).

| File | Content |
|---|---|
| `employee_tools.py` | The tools of the role `support`, and the desk that sends every call to the engine unchanged |
| `employee_customer.py` | The scripted customer in English, German and Greek |
| `employee_workflow.py` | The fixed workflow: `W-O` (perfect reader), `W-P` (prompted reader), `W-A` (with the WS3c adapter) |
| `employee_agent.py` | Free use of the tools: `T-P` (prompt), `T-R` (prompt and retrieved text) |
| `employee_model.py` | Loads the models and generates in batches on the CPU. The only file that needs torch |
| `employee_run.py` | Runs one arm |
| `employee_export.py` | Traces and contracts for `codeproof eval agent` |
| `employee_report.py` | Checks the criteria and describes each arm |

## Run

```bash
cargo build --release --locked
```

```bash
cd employees && python employee_run.py W-O 1 /tmp/b3-try --small
```

```bash
CODEPROOF_BIN=/path/to/codeproof python employee_report.py /tmp/b3-try 1 /tmp/b3-report
```

`W-O`, `NULL`, `YES` and `REF` need no model and take a second. `W-A` needs the adapter weights of WS3c,
which are not in the repository.

## What stops an employee

The engine does, not this code. The tool list and the prompt only inform a model; a call to another
tool is sent on and refused there. Which ticket and which role a call belongs to is set when the engine
starts and is not an argument.

Since rules version 3 (B4b) a reorder needs the customer's agreement: after `approvals.request` the engine's side
answers for the customer by the hidden goal (`confirm` in `bizlab serve`). B3's results were made before that.

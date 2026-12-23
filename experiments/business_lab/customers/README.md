# Simulated customers (phase B2)

Model customers for the Business Lab. The study is registered in
[`BL1_REGISTRATION.md`](../BL1_REGISTRATION.md). The test has run and waits for readers
([results](../../../docs/research/business_lab/BL1_RESULTS.md)).

| File | What it does |
|---|---|
| `customer_script.py` | the customer's instructions and the scripted employee's sentences |
| `customer_model.py` | runs a customer model, with one random stream for each turn |
| `customer_run.py` | holds the conversations through `bizlab serve` |
| `customer_checks.py` | automatic hints; never a verdict |
| `customer_packet.py` | makes the sheets for the readers, and checks them when they come back |
| `customer_report.py` | counts hints, time and tokens; never a verdict |
| `customer_ai_review.py` | the review by an AI session (amendment A2); never a human verdict |

The engine keeps the goal and the score to itself. This code gets the customer's card only.

```
cargo build --release -p bizlab-cli                       # in experiments/business_lab
python experiments/business_lab/customers/customer_run.py qwen 101 OUT_DIR --per-language 4
```

Everything here is synthetic. No result describes real customers.

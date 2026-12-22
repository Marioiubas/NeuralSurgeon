# Simulated customers (phase B2)

Model customers for the Business Lab. The study is registered in
[`BL1_REGISTRATION.md`](../BL1_REGISTRATION.md).

| File | What it does |
|---|---|
| `script.py` | the customer's instructions and the scripted employee's sentences |
| `model.py` | runs a customer model, with one random stream for each turn |
| `run.py` | holds the conversations through `bizlab serve` |
| `checks.py` | automatic hints; never a verdict |
| `packet.py` | makes the sheets for the readers, and checks them when they come back |

The engine keeps the goal and the score to itself. This code gets the customer's card only.

```
cargo build --release -p bizlab-cli                       # in experiments/business_lab
python experiments/business_lab/customers/run.py qwen 101 OUT_DIR --per-language 4
```

Everything here is synthetic. No result describes real customers.

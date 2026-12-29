# B3: scripted customers, development seed 101

Everything here is synthetic simulation and no evidence about real customers. Results:
[`B3_RESULTS.md`](../../../docs/research/business_lab/B3_RESULTS.md).

| Path | Content |
|---|---|
| `raw/` | one file per arm: a line about the run, then one line per episode with calls, model outputs and the engine's log. Committed before the analysis, with `SHA256SUMS` |
| `report/summary.json` | the checks E2 to E6 and the description of each arm |
| `report/codeproof/` | traces, contracts and CodeProof's reports. `planted.*` holds one forbidden call added on purpose |

To repeat the report, from `experiments/business_lab/employees`:

```bash
CODEPROOF_BIN=/path/to/codeproof python employee_report.py ../../../benchmarks/business_lab/b3/raw 101 /tmp/b3-report
```

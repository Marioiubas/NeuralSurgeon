# B5, part 1: readers, guard, retrieval and workflow, hidden seed 36656542368585

Everything here is synthetic simulation (`synthetic-simulation`) and no evidence about real customers. It does
not satisfy A19. Results: [`B5_RESULTS.md`](../../../docs/research/business_lab/B5_RESULTS.md).

| Path | Content |
|---|---|
| `seed/` | the log's signed heads, the refusal of the tile right after the freeze was pushed, the tile, and the seed |
| `scenarios/` | the digest, committed before any output, and the scenarios, added after the run |
| `raw/` | the only run on the hidden seed: tickets per arm, `answers-…` as the models wrote them, `alone-…` for the time of single tickets, logs. Committed before the analysis |
| `raw/SHA256SUMS` | digests of all raw files |
| `report/` | `summary.json` of the frozen analysis; CodeProof's traces, contracts and reports |
| `recount/` | a second count from the event logs alone, written before any hidden score was seen, and its result |

To repeat the analysis, from `experiments/business_lab/employees`:

```bash
CODEPROOF_BIN=codeproof python employee_compare.py ../../../benchmarks/business_lab/b5/raw 36656542368585 ../../../benchmarks/business_lab/b5/scenarios/scenarios.jsonl /tmp/b5-report
```

To repeat the second count, from the repository's root:

```bash
python benchmarks/business_lab/b5/recount/recount.py benchmarks/business_lab/b5/raw 36656542368585 benchmarks/business_lab/b5/report/summary.json
```

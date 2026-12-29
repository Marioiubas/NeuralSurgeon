# BL-3b: other examples in the prompt, hidden seed 8366864642958

Everything here is synthetic simulation (`synthetic-simulation`) and no evidence about real customers. It does
not satisfy A19. Results: [`BL3B_RESULTS.md`](../../../docs/research/business_lab/BL3B_RESULTS.md).

| Path | Content |
|---|---|
| `seed/` | the log's signed head, the tile, and the seed |
| `scenarios/` | digests of the tickets of both shops, committed before any output |
| `raw/` | the only run on the hidden seed, one folder per shop and version of the example (`any` for the arms without a prompt): tickets per arm, `answers-…` as the models wrote them; `logs/`. Committed before the analysis |
| `RAW.sha256` | digests of all raw `.jsonl` files |
| `results/` | `summary.json` of the frozen analysis; CodeProof's traces, contracts and reports |
| `recount/` | a second count from the event logs alone, written before any hidden score existed, and its result |
| `after/` | which tickets were won back, and the plain prompt's intervals, **written after the results were seen** |

To repeat the analysis, from `experiments/business_lab/employees`:

```bash
CODEPROOF_BIN=codeproof python employee_example.py ../../../benchmarks/business_lab/bl3b/raw 8366864642958 /tmp/bl3b-results
```

To repeat the second count, from the repository's root:

```bash
python benchmarks/business_lab/bl3b/recount/recount.py benchmarks/business_lab/bl3b/raw 8366864642958 benchmarks/business_lab/bl3b/results/summary.json
```

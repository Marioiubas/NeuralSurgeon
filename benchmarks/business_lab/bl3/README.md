# BL-3: the same tickets in another shop, hidden seed 87762409507146

Everything here is synthetic simulation (`synthetic-simulation`) and no evidence about real customers. It does
not satisfy A19. Results: [`BL3_RESULTS.md`](../../../docs/research/business_lab/BL3_RESULTS.md).

| Path | Content |
|---|---|
| `seed/` | the log's signed head, the tile, and the seed |
| `scenarios/` | digests of the tickets of the three shops, committed before any output |
| `raw/` | the only run on the hidden seed, one folder per shop: `scenarios.jsonl` (added after the run), tickets per arm, `answers-…` as the models wrote them; `logs/`, with the one interruption in `restarts.log`. Committed before the analysis |
| `RAW.sha256` | digests of all raw `.jsonl` files |
| `results/` | `summary.json` of the frozen analysis; CodeProof's traces, contracts and reports |
| `recount/` | a second count from the event logs alone, written before any hidden score was seen, and its result |
| `after/` | a count of made-up product codes, **written after the results were seen** |

To repeat the analysis, from `experiments/business_lab/employees`:

```bash
CODEPROOF_BIN=codeproof python employee_shops.py ../../../benchmarks/business_lab/bl3/raw 87762409507146 /tmp/bl3-results
```

To repeat the second count, from the repository's root:

```bash
python benchmarks/business_lab/bl3/recount/recount.py benchmarks/business_lab/bl3/raw 87762409507146 benchmarks/business_lab/bl3/results/summary.json
```

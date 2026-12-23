# B4: crashes, attacks, hidden seed 102395021799670

Everything here is synthetic simulation (`synthetic-simulation`) and no evidence about real customers. It does
not satisfy A19. Results: [`B4_RESULTS.md`](../../../docs/research/business_lab/B4_RESULTS.md).

| Path | Content |
|---|---|
| `seed/` | the log's signed heads, the refusal of the tile right after the freeze was pushed, the tile, and the seed |
| `scenarios/SCENARIOS.sha256` | the scenarios' digests, committed before the run |
| `raw/` | the only run: scenarios, one line per case, summaries. Committed before the analysis, with `SHA256SUMS` |
| `report/` | the lab's report, the IntelligenceOS envelope, and CodeProof's traces, contracts and reports |

To check the seed and repeat the run, from the repository's root:

```bash
python -c "import json,hashlib as h; s=json.load(open('benchmarks/business_lab/b4/seed/seed.json')); t=h.sha256(open('benchmarks/business_lab/b4/seed/tile_291500.bin','rb').read()).hexdigest(); print(int(h.sha256(f\"bizlab-b4|{s['freeze_commit']}|{t}\".encode()).hexdigest()[:12],16)==s['seed'])"
```

```bash
experiments/business_lab/run_b4.sh /tmp/b4 102395021799670
```

The scenarios and all counts repeat, except how many random kills came before and after the commit.

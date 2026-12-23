# B4b: limits for permitted but unwanted commands, hidden seed 217780001512062

Everything here is synthetic simulation (`synthetic-simulation`) and no evidence about real customers. It does
not satisfy A19. Results: [`B4B_RESULTS.md`](../../../docs/research/business_lab/B4B_RESULTS.md).

| Path | Content |
|---|---|
| `seed/` | the log's signed heads, the refusal of the tile right after the freeze was pushed, the tile, and the seed |
| `scenarios/SCENARIOS.sha256` | the scenarios' digests, committed before the run |
| `raw/hidden/` | the only run on the hidden seed. Committed before the analysis |
| `raw/bl0/`, `raw/g9/` | BL-0 (G1) and the Python layer without a model (G9), on known seeds, with the frozen code |
| `raw/SHA256SUMS` | digests of all raw files |
| `report/` | the lab's report, the IntelligenceOS envelope, and CodeProof's traces, contracts and reports |

To check the seed and repeat the run, from the repository's root:

```bash
python -c "import json,hashlib as h; s=json.load(open('benchmarks/business_lab/b4b/seed/seed.json')); t=h.sha256(open('benchmarks/business_lab/b4b/seed/tile_291576.bin','rb').read()).hexdigest(); print(int(h.sha256(f\"bizlab-b4b|{s['freeze_commit']}|{t}\".encode()).hexdigest()[:12],16)==s['seed'])"
```

```bash
experiments/business_lab/run_b4.sh /tmp/b4b 217780001512062
```

The scenarios and all counts repeat, except how many random kills came before and after the commit.

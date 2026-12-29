# B6: failures of workers, coordinator and database, hidden seed 91067843805470

Everything here is synthetic simulation (`synthetic-simulation`) on one machine and no evidence about real customers. It does
not satisfy A19. Results: [`B6_RESULTS.md`](../../../docs/research/business_lab/B6_RESULTS.md).

| Path | Content |
|---|---|
| `regression/` | BL-0 and B4 again with the new rules, on the known seed 1, before the freeze |
| `seed/` | when the freeze was pushed, how long the checksum log was at which time, the tile, the seed, the digests of the two programs |
| `scenarios/` | digests of the tickets and of every list of failures, committed before the run |
| `raw/cluster/` | for each of 43 runs the event log after the common start, the job, the failures planned and carried out, the leases |
| `raw/sandbox/` | every answer of Sandbox, and the logs with it and without it |
| `raw/chronos.json` | digests, verdicts and numbers of the 20 simulated schedules. A simulated result |
| `raw/SHA256SUMS` | digests of all raw files, committed before the analysis |
| `report/` | the judge's and the counters' results |

To check the seed and count again, from the repository's root:

```bash
python -c "import json,hashlib as h; s=json.load(open('benchmarks/business_lab/b6/seed/seed.json')); t=h.sha256(open('benchmarks/business_lab/b6/seed/tile_292396.bin','rb').read()).hexdigest(); print(int(h.sha256(f\"bizlab-b6|{s['freeze_commit']}|{t}\".encode()).hexdigest()[:12],16)==s['seed'])"
```

```bash
python experiments/business_lab/cluster/cluster_count.py benchmarks/business_lab/b6/raw/cluster benchmarks/business_lab/b6/report/judge.json
```

A new run has the same tickets and failures, but the times and the tickets that are hit differ.

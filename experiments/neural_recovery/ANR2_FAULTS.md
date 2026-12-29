# ANR-2: the new faults, and where the hidden seeds come from

Second step after the [freeze](ANR2_FREEZE.md) (commit `38330f3`). A separate AI session wrote [`anr2_new_faults.py`](anr2_new_faults.py) from [`ANR2_FAULT_BRIEF.md`](ANR2_FAULT_BRIEF.md) and `anr2_faults.py`; the record of its tool calls shows that it opened nothing else. About 142,000 model
tokens (allowed: 200,000). Only layout and import lines were changed afterwards. Strengths were set by `anr2_strengths.py` on seeds 200 to 204, not by hand. No choice of `doctor`, `simple` or `try` on a new fault has been looked at.

| Kind | Group | Belongs to the data | Strength used | Lost with `nothing`, early / late (median) |
|---|---|---|---|---|
| `missing_code` | data | yes | 0.002 | 1560 / 2000 |
| `huge_weights` | weights | no | 1 | 2000 / 2000 |
| `blown_momentum` | optimizer | no | 150 | 1480 / 1080 |
| `reversed_gradients` | step | no | 8 | 1660 / 1720 |
| `cloned_units` | weights | no | 0.5 | 1620 / 1780 |
| `missing_logarithm` | data | yes | 2.0 | 1360 / 1680 |
| `weights_as_momentum` | optimizer | no | 0.05 | 2000 / 880 |
| `huge_decay` | step | no | 1.0 | 1100 / 1120 |
| `lost_signs` | weights | no | 0.3 | 1660 / 1380 |
| `missing_mean` | data | yes | 10 | 440 / 480 |
| `garbage_momentum` | optimizer | no | 0.001 | 2000 / 2000 |
| `noisy_gradients` | step | no | 1.0 | 2000 / 2000 |
| `coarse_weights` | weights | no | not used: number 13 | 2000 / 2000 |
| `shifted_classes` | data | yes | not used: number 14 | 420 / 380 |

2,000 and more means about: not recovered. All 14 kinds passed the rules, W1 and W2; the first 12 are used.

## The seeds

The Go checksum database had 75097509 records when this was written. The seeds come from level-0 hash tile **293352**, records 75098112 to 75098367. None of them exists yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x293/352 -o tile
```

Seed i = first 8 hexadecimal digits of SHA-256(`anr2|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>|i`), read as a number. Seeds 1 to 10 are for the faults, 11 to 110 for the healthy cases.

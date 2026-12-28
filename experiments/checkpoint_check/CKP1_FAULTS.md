# CKP-1: the new faults

Written by a separate AI session after the freeze (`4d45411`), from [`CKP1_FAULT_BRIEF.md`](CKP1_FAULT_BRIEF.md) and `ckp1_faults.py` alone. Its tool calls were checked: it opened nothing else. It used 155,000 model tokens (200,000 were allowed). Its file was taken over
unchanged, except for the order and spacing of the imports.

`ckp1_faulttest.py` tried every kind at every strength in six practice worlds: no fault of construction in any of the 14 ([`kinds.json`](../../benchmarks/checkpoint_check/ckp1/hidden/kinds.json)). The test says nothing about harm or about `check`, and `check` was not run on them. The first 12 are used.

| | Kind | Group | Imitates |
|---|---|---|---|
| 1 | `shuffled_units` | weights | parts of a checkpoint joined in the wrong order |
| 2 | `label_leak` | data | the column with the answer left among the inputs |
| 3 | `lost_friction` | optimizer | a momentum schedule running past its end |
| 4 | `offset_gradients` | step | compressed gradients unpacked with a wrong zero point |
| 5 | `low_rank` | weights | a compressed copy loaded by mistake |
| 6 | `running_total` | data | meters sending their running count |
| 7 | `swapped_moments` | optimizer | Adam's two lists read in the wrong order |
| 8 | `unscaled_loss` | step | the factor of half-precision training left in the gradients |
| 9 | `swapped_columns` | data | a data file with its columns in another order |
| 10 | `reset_layers` | weights | layers missing in a checkpoint and left fresh |
| 11 | `one_bit_gradients` | step | only the signs of the gradients sent |
| 12 | `restarted_counter` | optimizer | a run continued with a wrong step number |
| – | `shrunk_weights`, `row_numbers` | weights, data | reserve, not used |

The author expects some kinds to do little harm even at full strength (`restarted_counter`, `label_leak`, `swapped_columns`, `swapped_moments`) and `lost_friction` to help a little when weak. By the registration, kinds that cost `newest` less than 50 steps on average do not count for K2.

## The seeds

Tile **293434** of the Go checksum database (`https://sum.golang.org/tile/8/0/x293/434`). When this was written the log had 75118711 records, so the tile did not exist: it is complete at 75119360. Seeds as in [`CKP1_FREEZE.md`](CKP1_FREEZE.md), from the commit that adds this page.

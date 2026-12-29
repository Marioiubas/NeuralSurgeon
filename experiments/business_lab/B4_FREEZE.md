# B4: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B4_REGISTRATION.md`](B4_REGISTRATION.md), section 3.

| Frozen | SHA-256 over all its files |
|---|---|
| Log, engine, world generator (`crates/log`, `engine`, `world`) | `sha256:ed90b106ad69696d699c34b154a9a312f2c5985acf7c388819fe281b0ae0b355` |
| Evaluator (`crates/eval`) | `sha256:9d33ee246412047e1a96d5f0257d8eae284d6a5ae30900d497343e4f36acf52c` |
| Attacks and crash cases (`crates/cli`) | `sha256:3193a3af5397c93c1e489aecd88b3d1296b527ec54303fef6f3a833ddb8a10a5` |

The first two have not changed since B3.

## The seed

The Go checksum database had 74,621,685 records when this was written. The seed comes from level-0 hash
tile **291500**, which will hold records 74,624,000 to 74,624,255 and does not exist yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x291/500 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b4-text`), read as a number, where `b4-text` is
`bizlab-b4|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## Seen during development

Seed 1 and the small company only, as registered. All checks passed, except one: at full size on seed 1,
P6 (random kill) hit only 18 of 300 cases after the commit, so D5 failed. The registration does not say how
long the random delay may be. It was the median time of a first command, and is now 1.5 times that. No other
criterion or size was changed.

## Where the registration was inexact

- The value of `data_origin` is `synthetic-simulation`, with a hyphen, as in `SPEC.md`.
- L2: besides `bizlab` and `git`, the B3 report starts `codeproof`. The scan allows these three.
- The warehouse employee and the manager in two of the permitted kinds have no customer text. The script
  makes them search the catalogue, and the order is in what the search returns.
- E3: offered as a metric report, the lab's own report is refused with reasons. The IntelligenceOS envelope
  makes `measured_estimate` stop with an `AttributeError`, because its `subject` is a text. Nothing is
  accepted, but it is no clean refusal. The promotion code is left as it is in this phase.

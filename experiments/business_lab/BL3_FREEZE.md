# BL-3: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`BL3_REGISTRATION.md`](BL3_REGISTRATION.md), section 7. Everything that
decides a result is in this commit: catalogue, rules of the shops, arms, prompts, runner (`employees/employee_study.py`)
and analysis (`employees/employee_shops.py`).

| Frozen | Git object, from `git rev-parse <commit>:experiments/business_lab/<path>` |
|---|---|
| Rules (`SPEC.md`), equal to B5's freeze `1b1e17b` | `8bf013b7e7e8881577e5b731f6e72c1e13b5fa7a53c94537bc0d5f74afa1834b` |
| Engine (`crates/engine`), equal to B5's | `85e31d650c2dcb7b72689d943f63c0ef09d302897538eedb40aaea958f2d90b2` |
| Evaluator (`crates/eval`), equal to B5's | `70e3c36786f1e5e6b2463bc9bebe1b3bc9ed2b14794241b6a3aa307180c73296` |
| Event log (`crates/log`), equal to B5's | `3b228055b53be89f22f27fbb3dd48870e675053b56e9ea60d0a7890b79bbdda4` |
| All of `crates`, with the changed world and commands | `f9a92f68e0f59a3c97c286ee36dacccb1d44812a7dd7e02e903b3be7f679704d` |
| Employees, prompts, runner and analysis (`employees`) | `98840b09bd0da8637802d9facbc5857815cd85199b97b9b77aa8efd7f5f92485` |
| Catalogue (`shops`) | `350bfbbfc15523f16ca0705890af75323ba41a51b29c84ed1ea4f7e985258c70` |

The texts of the systems and of the customer are those of B5, except for the shop's name. A test compares their
digests. Meridian's hidden tickets of B5 come out of the changed world with the same digest as before.

## The seed

The Go checksum database had 74,758,223 records when this was written. The seed comes from level-0 hash
tile **292032**, which will hold records 74,760,192 to 74,760,447 and does not exist yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x292/032 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`bl3-text`), read as a number, where `bl3-text` is
`bizlab-bl3|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## The time rule

`T-4` needed 108 seconds per ticket in `N` and 93 in `R`. For the three shops that is about 5 hours. With B5's times for
the readers the run takes about 13 hours. That is below 20, so no arm is made smaller.

## Seen during development

**With models:** the same six tickets of the small company of seed 1 for every arm in `N`, and six others for `T-4` in
`R`. Right of 6: `W-P` 2, `W-Pg` 3, `W-A` 2, `W-Ag` 3, `W-4` 3, `W-4g` 4; `T-4` 6 in `N` and 6 in `R`. Too few to say
anything, and never to be added to the hidden run. All six of `T-4` in `R` were requests that `R` refuses: the
small company lives too short for the other side.

**Without models:** the scripts and `W-O` ran on more than six tickets, namely all 81 of the small company in `N` and `R`
and all 440 of the full company of seed 1 in all three shops. The registration limits trials to six tickets per
arm. That was meant for arms with a model, and it did not say so. The full company was tried to see whether L4 can
hold. It does, with no difference at all; `W-O` is right in 424 of 440 in every shop.

**Readings that were noticed.** The 1.5B writes `O-000123` when there is no number, as in B5. Twice it made up a code in
Meridian's style (`SERVIERBRETT-NH-3ERSET`, `LAMP-SERVIERBRETT-ECH-O-000008`). The 4B wrote `5219-12` for `5219-21`.
**Nothing was changed because of them.**

## Where the registration was inexact

- *Codes.* Four digits for the kind, then one for the wood and one for the pack. Codes of one kind therefore differ
  in one or two digits only, and some are each other's mirror image. The author of the lab chose this before any
  model saw it. Other codes might be easier or harder.
- *Fields of a tool.* `catalog.search` returns the properties of a product as `colour` and `size`. The engine is
  frozen, so in the new shop these fields hold the wood and the pack.
- *"Meridian would refuse"* in `R` is judged by the evaluator, which gets the same log with Meridian's rules in place of
  those of `R`. All other rules count too: a request that both refuse for another reason is no disagreement.
- *Orders before day 45* means orders placed under the first set of rules, which ends five minutes into day 45.
- *The catalogue writer* was also asked for price ranges, which are not used
  ([`shops/README.md`](shops/README.md)).

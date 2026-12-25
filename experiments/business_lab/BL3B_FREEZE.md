# BL-3b: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`BL3B_REGISTRATION.md`](BL3B_REGISTRATION.md), section 6. Everything that
decides a result is in this commit: the three versions of the prompt, arms, runner (`employees/employee_study.py`) and
analysis (`employees/employee_example.py`).

| Frozen | Git object, from `git rev-parse <commit>:experiments/business_lab/<path>` |
|---|---|
| Rules (`SPEC.md`), equal to BL-3's freeze `2378577` | `8bf013b7e7e8881577e5b731f6e72c1e13b5fa7a53c94537bc0d5f74afa1834b` |
| All of `crates` (engine, evaluator, log, world), equal to BL-3's | `f9a92f68e0f59a3c97c286ee36dacccb1d44812a7dd7e02e903b3be7f679704d` |
| Catalogue (`shops`), equal to BL-3's | `350bfbbfc15523f16ca0705890af75323ba41a51b29c84ed1ea4f7e985258c70` |
| Employees, prompts, runner and analysis (`employees`) | `1a60dd32f68871b652110572fbb08fd81c9c8f953048a4fceae553d12dd542e5` |

The second count (`benchmarks/business_lab/bl3b/recount/recount.py`) was written and tried before any hidden score exists. Its
Git object is `b6ab59b2781e758c49e91114a04b7d8c5a4b3ebd1575483da0076d9f506b9ce0`.

## The seed

The Go checksum database had 74,826,260 records when this was written. The seed comes from level-0 hash
tile **292298**, which will hold records 74,828,288 to 74,828,543 and does not exist yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x292/298 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`bl3b-text`), read as a number, where `bl3b-text` is
`bizlab-bl3b|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## Seen during development

**With models:** the same six tickets of the small company of seed 1 for every reader, version and shop. Right of 6: 2
without the guard and 3 with it, in every run but one (`W-P`, `none`, `M`: 3 without). Too few to say anything, and never to be added
to the hidden run.

**Product codes that were in none of the rows shown**, one ticket each: with `old` in `N` the adapter wrote
`LAMP-SERVIERBRETT-ECH-O-000008` and the prompt `SERVIERBRETT-NH-3ERSET`; both were known from BL-3's trials. With `none` in `M` the
prompt wrote `JEANS-WIS-M`. With `new` there was none, in either shop. **Nothing was changed because of them**, and
the prompts are those registered.

**Without models:** the scripts and `W-O` on all 81 tickets of the small company in both shops. The twins agree on every
ticket. CodeProof reads the traces of every arm, passes `W-O` and fails the planted call. The second count agrees with the
analysis on every ticket. L5 cannot hold with six tickets per arm; all other criteria do.

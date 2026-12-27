# Business Lab

A simulated company with persistent state, for testing agents that handle returns, exchanges
and reorders. Phase B1: the engine, the scripted company and the evaluator. Phase B2: customers
played by small models, in [`customers/`](customers/README.md); **tested: not good enough by AI review**
([results](../../docs/research/business_lab/BL1_RESULTS.md)). Phase B3: support employees on restricted tools, with
scripted customers, in [`employees/`](employees/README.md)
([results](../../docs/research/business_lab/B3_RESULTS.md)). Phase B4: crashes, attacks, a hidden seed and exports
([results](../../docs/research/business_lab/B4_RESULTS.md)). Phase B4b: three new limits in the engine
([results](../../docs/research/business_lab/B4B_RESULTS.md)). Phase B5, part 1: readers and structures compared, with
scripted customers ([results](../../docs/research/business_lab/B5_RESULTS.md)). BL-3: the same tickets in another shop
([results](../../docs/research/business_lab/BL3_RESULTS.md)). BL-3b: the same with other examples in the prompt
([results](../../docs/research/business_lab/BL3B_RESULTS.md)). Phase B6: scripted episodes as jobs on several workers
with real failures, and the tools inside Sandbox ([results](../../docs/research/business_lab/B6_RESULTS.md)). Phase B6b: language models as these workers, with and
without a notebook of their answers ([results](../../docs/research/business_lab/B6B_RESULTS.md)). `cut/` does it with machines that lose their network
([results](../../docs/research/business_lab/B6C_RESULTS.md)).

Everything is synthetic. Results from here are never evidence about real customers; that needs
real e-mails (protocol amendment A19).

| Path | Content |
|---|---|
| [`SPEC.md`](SPEC.md) | The rules. Engine and evaluator are written separately from it |
| [`BL0_REGISTRATION.md`](BL0_REGISTRATION.md) | The checks, sizes and criteria, fixed before the code |
| [`BL1_REGISTRATION.md`](BL1_REGISTRATION.md) | How the model customers are judged |
| [`B3_REGISTRATION.md`](B3_REGISTRATION.md) | The employees' arms, tools and criteria |
| [`B4_REGISTRATION.md`](B4_REGISTRATION.md), [`B4_FREEZE.md`](B4_FREEZE.md) | Crashes, attacks, exports; what was frozen and the rule for the hidden seed |
| [`B4B_REGISTRATION.md`](B4B_REGISTRATION.md), [`B4B_FREEZE.md`](B4B_FREEZE.md) | Limits for permitted but unwanted commands, rules version 3 |
| [`B5_REGISTRATION.md`](B5_REGISTRATION.md) | Readers, guard, retrieval and workflow compared, with scripted customers |
| [`B5_FREEZE.md`](B5_FREEZE.md) | What is frozen for B5, the trials seen before, and where its hidden seed comes from |
| [`BL3_REGISTRATION.md`](BL3_REGISTRATION.md) | The same systems in another shop with other products and rules; run 2026-12-24 and 25. Its catalogue is in [`shops`](shops/README.md) |
| [`BL3_FREEZE.md`](BL3_FREEZE.md) | What is frozen for BL-3, and the source of its hidden seed |
| [`BL3B_REGISTRATION.md`](BL3B_REGISTRATION.md) | Follow-up to BL-3: only the example of a product code in the prompt changes. Registered, frozen and run 2026-12-25 ([`BL3B_FREEZE.md`](BL3B_FREEZE.md)) |
| [`B6_REGISTRATION.md`](B6_REGISTRATION.md), [`B6_FREEZE.md`](B6_FREEZE.md) | Episodes as jobs on several workers with real failures, tools inside Sandbox, schedules checked by Chronos. Run 2026-12-25 |
| [`B6B_REGISTRATION.md`](B6B_REGISTRATION.md), [`B6B_FREEZE.md`](B6B_FREEZE.md) | Language models as workers that are killed and start again, with and without a notebook of their answers. Run 2026-12-25 and 26 |
| `crates/log` | Event format: the only code the engine and the evaluator share |
| `crates/engine` | State, commands, permissions, PostgreSQL store |
| `crates/eval` | Audit of a log, second implementation of the rules, scoring |
| `crates/world` | The 90-day company, also as another shop; hidden goals, the scripts `NULL`, `YES` and `REF` |
| `crates/cli` | `bizlab`, which runs the checks and serves conversations to other programs |
| `cluster/` | Failures, runner and counter for ComputeMesh; the Sandbox checks |
| `customers/` | Model customers in Python |
| `employees/` | Support employees in Python: scripts, a fixed workflow, and free tool use |
| `evidence/` | Exporters for CodeProof and IntelligenceOS, and scans of the lab's code and data |

## Run

It needs Rust 1.89 or newer and PostgreSQL 15 or newer, installed but not running. The script starts a
temporary server on a Unix socket, runs every check without a network, and removes the server.

```bash
./run_bl0.sh /tmp/bl0-quick quick
```

Without `quick` it runs the registered sizes. The crashes and attacks run the same way, with a seed:

```bash
./run_b4.sh /tmp/b4-quick 1 quick
```

B6 needs ComputeMesh (`CMESH_BIN`) and Sandbox (`SANDBOX_BIN`), built from their own sources; see the head of each program in
`cluster/`. The restart rules alone can be checked without them, as root, in a few seconds:

```bash
cluster/quick.sh
```

The rules have version 4 since B6. BL-3 and BL-3b compare the rules they ran under with those in the repository, so they are
recounted at a commit up to `4a0e820`.

## Storage

The table `events` is the only truth. A command runs in one transaction that locks its run,
reads what other workers added, decides, and appends. A unique index allows one effect for each
command key, and triggers refuse updates, deletes and truncation. An owner of the database can
remove these triggers; a changed event then breaks the hash chain, and a completely rewritten
log no longer matches the digest recorded elsewhere.

# Business Lab

A simulated company with persistent state, for testing agents that handle returns, exchanges
and reorders. Phase B1: the engine, the scripted company and the evaluator. Phase B2: customers
played by small models, in [`customers/`](customers/README.md); **tested: not good enough by AI review**
([results](../../docs/research/business_lab/BL1_RESULTS.md)). Phase B3: support employees on restricted tools, with
scripted customers, in [`employees/`](employees/README.md)
([results](../../docs/research/business_lab/B3_RESULTS.md)).

Everything is synthetic. Results from here are never evidence about real customers; that needs
real e-mails (protocol amendment A19).

| Path | Content |
|---|---|
| [`SPEC.md`](SPEC.md) | The rules. Engine and evaluator are written separately from it |
| [`BL0_REGISTRATION.md`](BL0_REGISTRATION.md) | The checks, sizes and criteria, fixed before the code |
| [`BL1_REGISTRATION.md`](BL1_REGISTRATION.md) | How the model customers are judged |
| [`B3_REGISTRATION.md`](B3_REGISTRATION.md) | The employees' arms, tools and criteria |
| `crates/log` | Event format: the only code the engine and the evaluator share |
| `crates/engine` | State, commands, permissions, PostgreSQL store |
| `crates/eval` | Audit of a log, second implementation of the rules, scoring |
| `crates/world` | The 90-day company, hidden goals, the scripts `NULL`, `YES` and `REF` |
| `crates/cli` | `bizlab`, which runs the checks and serves conversations to other programs |
| `customers/` | Model customers in Python |
| `employees/` | Support employees in Python: scripts, a fixed workflow, and free tool use |

## Run

It needs Rust 1.89 or newer and PostgreSQL 15 or newer, installed but not running. The script starts a
temporary server on a Unix socket, runs every check without a network, and removes the server.

```bash
./run_bl0.sh /tmp/bl0-quick quick
```

Without `quick` it runs the registered sizes.

## Storage

The table `events` is the only truth. A command runs in one transaction that locks its run,
reads what other workers added, decides, and appends. A unique index allows one effect for each
command key, and triggers refuse updates, deletes and truncation. An owner of the database can
remove these triggers; a changed event then breaks the hash chain, and a completely rewritten
log no longer matches the digest recorded elsewhere.

# Security

NeuralSurgeon runs inside your training process, reads files it wrote, and serves a local web UI that can change a running training job. This page describes what it trusts and how to keep it that way.

## Supported versions

NeuralSurgeon is pre-release (0.x). Only the latest 0.x release, and `main`, get security fixes.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository ("Security" tab → "Report a vulnerability") rather than a public issue. Include the version, how to reproduce, and the impact you see.

## Trust boundaries

**The run directory is trusted data you control.** Whoever can write to `runs/<run>/` can:

- replace snapshots;
- write commands to `control/inbox/`, which a live session applies: change the LR, freeze layers, stop training.

Keep run directories on storage only you (or your team) can write to. This is the same trust you already give your checkpoints.

**Checkpoints and snapshots load safely by default.** Every `.pt` file (snapshots, black boxes, files passed to `neuralsurgeon diff`) is loaded with `torch.load(weights_only=True)`, which refuses arbitrary pickled objects.

- A file that needs more than tensors and plain containers raises `UntrustedFileError`.
- Pass `trust=True` (Python) or `--trust` (CLI) only for files from a source you trust: unpickling can run arbitrary code.

**The web UI requires a token.** `neuralsurgeon open` binds to `127.0.0.1` and prints a URL with a random token, as Jupyter does.

- Opening that URL sets an `HttpOnly`, `SameSite=Strict` cookie. Every `/api` request needs the cookie, an `Authorization: Token …` header, or `?token=`.
- This matters on shared machines (GPU nodes, jump hosts), where other users can reach `localhost`.
- Set the token yourself with `--token` or `$NEURALSURGEON_TOKEN`.
- `--no-token` turns authentication off. Use it only on a single-user machine.

**Surgery over HTTP has three more checks.** `POST /api/surgery` additionally requires:

- a custom `X-NeuralSurgeon: 1` header. Browsers send a CORS preflight for it, which the server never approves, so other web pages can't post commands.
- a `Host` header naming a local address, which blocks DNS-rebinding attacks.

**Exposing the server.** `--host 0.0.0.0` makes the server reachable from the network over plain HTTP, and the token can then be sniffed.

- Prefer an SSH tunnel: `ssh -L 7777:localhost:7777 gpu-node`.
- If you must expose it, put it behind a TLS reverse proxy.

**The experimental promotion registry (`neuralsurgeon.personalize`) trusts its folder.** Whoever can write the registry folder can change its deployment log. Keep it on storage only you can write (mode 0700). Its checks, and what they do not cover, are in [docs/research/SECURE_PROMOTION_CONTRACT.md](docs/research/SECURE_PROMOTION_CONTRACT.md); the 2026-12-30 review is in [docs/research/PROMOTION_SECURITY_REVIEW.md](docs/research/PROMOTION_SECURITY_REVIEW.md).

## What NeuralSurgeon does not do

- No network access of its own: no telemetry, no update checks.
- No code execution from run data, unless you load files with `trust=True`.

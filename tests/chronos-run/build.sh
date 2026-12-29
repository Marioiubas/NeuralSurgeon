#!/usr/bin/env bash
# Takes one of the pinned commits and gate.c to BUILD, and writes down what is there.
#   build.sh COMMIT BUILD [PYTHON]
# PYTHON needs what NeuralSurgeon needs (torch, numpy, pyarrow), and has to be 3.12 or later. NeuralSurgeon itself is
# used from BUILD/source.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=${3:-python3}
pin=$(sed -n 's/^    "\('"$1"'[0-9a-f]*\)": .*$/\1/p' "$here/harness.py")
[ "${#pin}" = 64 ] || { echo "build.sh: $1 is not one of harness.py's pins" >&2; exit 2; }
mkdir -p "$2"
out=$(cd "$2" && pwd)
[ ! -e "$out/source" ] || { echo "build.sh: $out has a source already; take a new folder" >&2; exit 2; }
git -C "$here" cat-file -e "$pin^{commit}" 2>/dev/null || git -C "$here" fetch -q --depth 1 origin "$pin"
mkdir "$out/source"
# git archive and not a worktree: nothing is left behind in the clone.
git -C "$(git -C "$here" rev-parse --show-toplevel)" archive --format=tar -o "$out/source.tar" "$pin" neuralsurgeon
tar -x -C "$out/source" -f "$out/source.tar"
[ -f "$out/source/neuralsurgeon/store.py" ]
gcc -std=gnu11 -Wall -Wextra -Werror -O2 -shared -fPIC -o "$out/gate.so" "$here/gate.c" -ldl
"$python" -B - "$pin" "$out" "$here" <<'PY'
import json, sys
from pathlib import Path

pin, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
import torch
from harness import digests

info = {
    "revision": pin,
    **digests(out),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
}
(out / "build.json").write_text(json.dumps(info, indent=1) + "\n")
print(json.dumps(info, indent=1))
PY

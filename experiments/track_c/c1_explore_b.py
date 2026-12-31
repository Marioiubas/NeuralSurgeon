"""Exploratory, not registered: rank and value of the planted-edit site under exact patching and AtP.

Run from the repository root: python experiments/track_c/c1_explore_b.py [sizes...]
Values are fractions of the edit's effect (divided by Δ), as in the raw output.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import c1_analysis as A

LAYER = {"0.5b": 3, "1.5b": 3, "4b": 4}


def main() -> None:
    sizes = sys.argv[1:] or ["0.5b", "1.5b"]
    for z in sizes:
        d = json.loads(Path(f"benchmarks/track_c/c1/{z}.json").read_text())
        for r in d["B"]["edits"]:
            if not r["took"]:
                continue
            site = (A.ORDER["mlp"], LAYER[z], r["subject_last_pos"])
            res = []
            for m in ("exact", "atp"):
                rows = sorted(A.flat(r[m], ("attn", "mlp")), key=lambda x: (-x[1], x[0]))
                rank = next(i + 1 for i, (s, _) in enumerate(rows) if s == site)
                res.append(f"{m} rank {rank} value {dict(rows)[site]:.3f} (best {rows[0][0]} {rows[0][1]:.3f})")
            print(z, r["subject"], "|", " | ".join(res))


if __name__ == "__main__":
    main()

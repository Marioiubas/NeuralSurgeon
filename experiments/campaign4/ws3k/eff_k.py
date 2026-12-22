"""Campaign IV WS3k runner (amendment A20): one generation pass, WS3h's arm N on WS3k's items.

    python eff_k.py N WS3K_DATA - WS3C_RAW OUT

The system is exactly WS3h's N (configuration of record with TA retrieval), so its identity keeps
that name. Confidence scoring is skipped: no A20 arm uses it. Rules are applied in analyze_k.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ws3h"))
import eff_h  # noqa: E402

if __name__ == "__main__":
    if sys.argv[1] != "N":
        raise SystemExit("WS3k has one generation arm, N")
    eff_h.PRODUCER = "campaign4-ws3k-runner"
    eff_h.PROTOCOL = "CAMPAIGN_IV_PROTOCOL.md A20"
    eff_h.confidences = lambda model, tok, prompts, raws, keys: [None] * len(prompts)
    eff_h.main()

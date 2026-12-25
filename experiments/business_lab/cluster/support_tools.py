"""Writes the tools of `support` for `bizlab mcp`, from the table that every employee of the lab gets.

python support_tools.py > ../crates/cli/src/support_tools.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "employees"))
import employee_tools


def text() -> str:
    tools = [{"name": n, "description": d, "inputSchema": s} for n, (d, s) in employee_tools.TOOLS.items()]
    return json.dumps(tools, indent=1) + "\n"


if __name__ == "__main__":
    sys.stdout.write(text())

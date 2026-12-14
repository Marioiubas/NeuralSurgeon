"""Snapshot size of a rank-8 LoRA on SmolLM2-135M: full snapshots vs frozen base written once.

python measure.py OUT_DIR    (writes OUT_DIR/measure.json)
"""

import json
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

import neuralsurgeon as ns

out = Path(sys.argv[1])
M = "HuggingFaceTB/SmolLM2-135M-Instruct"
R = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
res = {}
for mode in ("every", "once"):
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(M, revision=R, dtype=torch.float32, use_safetensors=True)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    x = torch.randint(0, 1000, (2, 32))
    with ns.inspect(
        model,
        opt,
        run=mode,
        runs_dir=out,
        snapshot_every=1,
        keep_snapshots=10,
        verbose=False,
        analyze=False,
        snapshot_frozen=mode,
    ) as s:
        for _ in range(4):
            loss = model(input_ids=x, labels=x).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    d = s.path / "snapshots"
    files = {f.name: f.stat().st_size for f in sorted(d.glob("*.pt"))}
    t0 = time.time()
    st = ns.Run(s.path).snapshot_model_state(2)
    load_s = time.time() - t0
    res[mode] = {
        "files": files,
        "step_file_mb": [round(v / 2**20, 1) for k, v in files.items() if k.startswith("step-")],
        "base_mb": round(files.get("frozen-base.pt", 0) / 2**20, 1),
        "total_mb": round(sum(files.values()) / 2**20, 1),
        "full_state_keys": len(st),
        "load_full_state_s": round(load_s, 2),
    }
    print(mode, json.dumps({k: v for k, v in res[mode].items() if k != "files"}))
(out / "measure.json").write_text(json.dumps(res, indent=1))

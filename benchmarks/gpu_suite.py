"""Run the GPU overhead benchmark and save the results for committing.

    python benchmarks/gpu_suite.py            # both models, ~15-30 minutes
    python benchmarks/gpu_suite.py --quick    # a 2-minute check that everything works

It checks that PyTorch can actually run on this GPU, then runs
benchmarks/overhead.py on the MLP and the transformer with --device cuda and
writes one JSON file per model to benchmarks/results/. Send those files back
unchanged: they record the commit, GPU, driver-visible CUDA version and every
timing, which is what makes the numbers quotable. See docs/GPU_BENCHMARK.md.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_gpu() -> str:
    import torch

    if not torch.cuda.is_available():
        sys.exit(
            "CUDA is not available to PyTorch. Install a CUDA build of PyTorch (see docs/GPU_BENCHMARK.md) "
            f"and check the NVIDIA driver. torch {torch.__version__}, built for CUDA {torch.version.cuda}."
        )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    archs = torch.cuda.get_arch_list()
    name = torch.cuda.get_device_name()
    if arch not in archs and not any(a.startswith("compute_") and int(a[8:]) <= major * 10 + minor for a in archs):
        sys.exit(
            f"This PyTorch build ({torch.__version__}, CUDA {torch.version.cuda}) has no kernels for {name} "
            f"({arch}); it supports {' '.join(archs)}. Install the CUDA 12.6 build instead:\n"
            "  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126"
        )
    # a real kernel launch, so a broken install fails here and not 10 minutes in
    x = torch.randn(256, 256, device="cuda")
    float((x @ x).sum())
    print(f"GPU OK: {name} ({arch}), torch {torch.__version__}, CUDA {torch.version.cuda}")
    return name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="tiny run to check the setup; results are not saved")
    a = p.parse_args()

    gpu = check_gpu()
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    day = datetime.date.today().isoformat()
    saved = []
    for model in ("mlp", "transformer"):
        cmd = [sys.executable, str(HERE / "overhead.py"), "--device", "cuda", "--model", model]
        if a.quick:
            cmd += ["--trials", "3", "--steps", "10", "--warmup", "5"]
        else:
            f = out / f"{day}-cuda-{slug}-{model}.json"
            cmd += ["--trials", "15", "--json", str(f)]
            saved.append(f)
        print("\n$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    if saved:
        print("\nDone. Send these files back unchanged:")
        for f in saved:
            print("  ", f)
    else:
        print("\nSetup works. Now run it without --quick.")


if __name__ == "__main__":
    main()

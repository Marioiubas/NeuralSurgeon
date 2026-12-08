# Running the GPU benchmark

This measures how much NeuralSurgeon slows down a training step on a real
NVIDIA GPU. The project has no GPU numbers yet; these will be the first.
It needs about 30 minutes, 1 GB of disk and any NVIDIA GPU from the GTX 900
series on (a GTX 1080 is fine). Nothing is installed system-wide: everything
goes into a folder you can delete afterwards.

## Steps

You need Python 3.10–3.13, git, and a current NVIDIA driver (`nvidia-smi`
should print the GPU). Close games and other GPU programs first: they distort
the timings.

Linux or macOS shell:

```bash
git clone https://github.com/Marioiubas/NeuralSurgeon.git
cd NeuralSurgeon
python -m venv .venv
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e .
python benchmarks/gpu_suite.py --quick
python benchmarks/gpu_suite.py
```

Windows (PowerShell): the same, except activate with
`.venv\Scripts\Activate.ps1` instead of `. .venv/bin/activate`.

`--quick` takes about two minutes and only checks that everything works. The
second command is the real run. At the end it prints the paths of two JSON
files in `benchmarks/results/`: send those back unchanged.

## If something goes wrong

- **"CUDA is not available"**: PyTorch was installed without GPU support, or
  the driver is missing. Re-run the `pip install torch --index-url …cu126` line
  and check `nvidia-smi`.
- **"has no kernels for …"**: the installed PyTorch build dropped support for
  this GPU generation (newer CUDA 12.8+ builds no longer include Pascal cards
  such as the GTX 10 series). Install the CUDA 12.6 build as the message says.
- **Anything else**: send the full output.

## What happens with the results

The JSON files record the commit, GPU name, PyTorch and CUDA versions and
every timing. They are committed to `benchmarks/results/` as they are, and
`docs/BENCHMARKS.md` quotes them with that provenance. A GTX 1080 run answers
the GPU question for one consumer card; it says nothing about data-center
GPUs, and the docs will say so.

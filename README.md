# NeuralSurgeon

**Chrome DevTools for neural network training:** a flight recorder, diagnostician and live-intervention tool for PyTorch runs.

```python
from neuralsurgeon import inspect

with inspect(model, optimizer=opt):
    train(model, dataset)
```

NeuralSurgeon watches every layer's activations, gradients, weights and optimizer state at low overhead. It detects training failures (vanishing or exploding gradients, dead units, numerical instability, common code bugs), finds the layer and step where each one started, and lets you replay, diff and operate on the run.

Status: design stage. See [VISION.md](VISION.md) for the full product vision, architecture and roadmap.

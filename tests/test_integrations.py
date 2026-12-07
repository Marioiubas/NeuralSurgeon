import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neuralsurgeon as ns


def test_closure_optimizer_steps(runs):
    """optimizer.step(closure): grads are read after the closure ran."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = torch.optim.SGD(m.parameters(), 0.05)
    x, y = torch.randn(32, 4), torch.randn(32, 1)

    def closure():
        opt.zero_grad()
        loss = F.mse_loss(m(x), y)
        loss.backward()
        return loss

    with ns.inspect(m, opt, runs_dir=runs, verbose=False) as s:
        for _ in range(10):
            opt.step(closure)
    r = ns.open(s.path)
    assert r.num_steps == 10
    assert len(r.series("0.weight", "rms", kind="grad")[0]) == 10  # grads seen on every step
    assert not [f for f in r.findings() if f["detector"] == "params_without_grad"]
    steps, loss = r.scalar("loss")
    assert len(loss) == 10 and loss[-1] < loss[0]


def test_loss_captured_from_backward(runs):
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), 0.01)
    with ns.inspect(m, opt, runs_dir=runs, verbose=False, analyze=False) as s:
        for _ in range(3):
            opt.zero_grad()
            for _ in range(2):  # accumulation: averaged
                (m(torch.ones(2, 4)).sum() * 0 + 2.0).backward()
            opt.step()
    _, loss = ns.open(s.path).scalar("loss")
    assert np.allclose(loss, 2.0)
    from neuralsurgeon import recorder

    assert torch.Tensor.backward is not recorder._backward  # unpatched


def test_lightning(tmp_path):
    L = pytest.importorskip("lightning")
    from neuralsurgeon.integrations.lightning import NeuralSurgeonCallback

    class Lit(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))

        def training_step(self, batch, _):
            x, y = batch
            return F.cross_entropy(self.net(x), y)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), 1e-2)

    torch.manual_seed(0)
    x = torch.randn(256, 8)
    ds = torch.utils.data.TensorDataset(x, (x.sum(1) > 0).long())
    cb = NeuralSurgeonCallback(verbose=False)
    trainer = L.Trainer(
        max_epochs=2,
        default_root_dir=tmp_path,
        callbacks=[cb],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(Lit(), torch.utils.data.DataLoader(ds, batch_size=32))
    runs = ns.list_runs(tmp_path / "neuralsurgeon")
    assert len(runs) == 1
    r = ns.open(runs[0])
    assert r.num_steps == 16
    assert len(r.series("net.0.weight", "rms", kind="grad")[0]) == 16
    steps, loss = r.scalar("loss")
    assert len(loss) == 16 and loss[-1] < loss[0]
    assert not [f for f in r.findings() if f["severity"] != "info"]


def test_huggingface_trainer(tmp_path):
    transformers = pytest.importorskip("transformers")
    from neuralsurgeon.integrations.huggingface import NeuralSurgeonCallback

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))

        def forward(self, x, labels=None):
            logits = self.net(x)
            out = {"logits": logits}
            if labels is not None:
                out["loss"] = F.cross_entropy(logits, labels)
            return out

    class DS(torch.utils.data.Dataset):
        def __init__(self):
            g = torch.Generator().manual_seed(0)
            self.x = torch.randn(128, 8, generator=g)

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return {"x": self.x[i], "labels": int(self.x[i].sum() > 0)}

    args = transformers.TrainingArguments(
        output_dir=str(tmp_path),
        per_device_train_batch_size=16,
        num_train_epochs=2,
        learning_rate=1e-2,
        report_to=[],
        save_strategy="no",
        logging_strategy="no",
        use_cpu=True,
        disable_tqdm=True,
    )
    trainer = transformers.Trainer(
        model=Tiny(), args=args, train_dataset=DS(), callbacks=[NeuralSurgeonCallback(verbose=False)]
    )
    trainer.train()
    runs = ns.list_runs(tmp_path / "neuralsurgeon")
    assert len(runs) == 1
    r = ns.open(runs[0])
    assert r.num_steps == 16
    assert r.meta["config"]["learning_rate"] == 1e-2
    steps, loss = r.scalar("loss")
    assert len(loss) == 16
    assert not [f for f in r.findings() if f["severity"] == "error"]


def test_lightning_surgery_stop(tmp_path):
    L = pytest.importorskip("lightning")
    from neuralsurgeon.integrations.lightning import NeuralSurgeonCallback

    class Lit(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))

        def training_step(self, batch, _):
            x, y = batch
            return F.cross_entropy(self.net(x), y)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), 1e-2)

    class Surgeon(L.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if trainer.global_step == 3:
                cb.session.surgeon.submit({"op": "freeze", "params": ["net.0"]})
            if trainer.global_step == 5:
                cb.session.surgeon.submit({"op": "stop"})

    torch.manual_seed(0)
    x = torch.randn(256, 8)
    ds = torch.utils.data.TensorDataset(x, (x.sum(1) > 0).long())
    cb = NeuralSurgeonCallback(verbose=False)
    trainer = L.Trainer(
        max_epochs=2,
        default_root_dir=tmp_path,
        callbacks=[cb, Surgeon()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    lit = Lit()
    trainer.fit(lit, torch.utils.data.DataLoader(ds, batch_size=32))
    r = ns.open(ns.list_runs(tmp_path / "neuralsurgeon")[0])
    assert r.num_steps < 16 and r.meta["status"] == "ok"
    assert r.snapshots()
    ops = [e["op"] for e in r.events if e["type"] == "surgery"]
    assert ops == ["freeze", "stop"]

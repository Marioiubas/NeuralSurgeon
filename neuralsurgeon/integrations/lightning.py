"""Lightning integration.

    from neuralsurgeon.integrations.lightning import NeuralSurgeonCallback

    trainer = L.Trainer(callbacks=[NeuralSurgeonCallback()])
    trainer.fit(model, datamodule)

Works with ``lightning`` and the older ``pytorch_lightning`` package. The loss
is captured from the tensor Lightning calls ``backward()`` on. Under DDP every
rank records (``all_ranks=False`` for rank 0 only). Runs are written to ``<default_root_dir>/neuralsurgeon``
unless ``runs_dir`` is given.
"""

from __future__ import annotations

import os
from typing import Any

try:
    from lightning.pytorch import Callback
except ImportError:  # pragma: no cover
    from pytorch_lightning import Callback  # type: ignore

from ..recorder import Session


class NeuralSurgeonCallback(Callback):
    def __init__(self, all_ranks: bool = True, **inspect_kwargs: Any):
        """all_ranks: under data parallelism, record every rank (runs/<name>/rank-<k>);
        live surgery then applies on all ranks at the same step. False records rank 0 only,
        and surgery is refused, since changing one replica would desync the others."""
        self.all_ranks = all_ranks
        super().__init__()
        self.kwargs = inspect_kwargs
        self.session: Session | None = None

    def on_fit_start(self, trainer, pl_module):
        if (not self.all_ranks and trainer.global_rank != 0) or self.session is not None:
            return
        kw = dict(self.kwargs)
        kw.setdefault("runs_dir", os.path.join(trainer.default_root_dir, "neuralsurgeon"))
        kw.setdefault("run", type(pl_module).__name__)
        kw.setdefault("stop_raises", False)  # a `stop` command ends fit() through trainer.should_stop
        self.session = Session(pl_module, None, **kw).start()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        s = self.session
        if s is not None and s.surgeon is not None and s.surgeon.stop_requested and not trainer.should_stop:
            s.save_snapshot(s.step_idx - 1)
            trainer.should_stop = True

    def on_fit_end(self, trainer, pl_module):
        self._close()

    def on_exception(self, trainer, pl_module, exception):
        self._close(exception)

    def _close(self, exc=None):
        if self.session is not None:
            self.session.close(exc)
            self.session = None

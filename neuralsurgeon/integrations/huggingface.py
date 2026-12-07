"""Hugging Face ``transformers.Trainer`` integration.

    from neuralsurgeon.integrations.huggingface import NeuralSurgeonCallback

    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      callbacks=[NeuralSurgeonCallback()])
    trainer.train()

Runs are written to ``<output_dir>/neuralsurgeon`` unless ``runs_dir`` is given.
Under DDP every rank records (``all_ranks=False`` for the main process only).
"""

from __future__ import annotations

import os
from typing import Any

from transformers import TrainerCallback

from ..recorder import Session


class NeuralSurgeonCallback(TrainerCallback):
    def __init__(self, all_ranks: bool = True, **inspect_kwargs: Any):
        """all_ranks: under data parallelism, record every rank (runs/<name>/rank-<k>);
        live surgery then applies on all ranks at the same step. False records rank 0 only,
        and surgery is refused, since changing one replica would desync the others."""
        self.all_ranks = all_ranks
        self.kwargs = inspect_kwargs
        self.session: Session | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if (not self.all_ranks and not state.is_world_process_zero) or model is None or self.session is not None:
            return
        kw = dict(self.kwargs)
        kw.setdefault("runs_dir", os.path.join(args.output_dir, "neuralsurgeon"))
        kw.setdefault("run", args.run_name or None)
        kw.setdefault("config", {"learning_rate": args.learning_rate,
                                 "per_device_train_batch_size": args.per_device_train_batch_size,
                                 "gradient_accumulation_steps": args.gradient_accumulation_steps,
                                 "max_grad_norm": args.max_grad_norm,
                                 "weight_decay": args.weight_decay})
        kw.setdefault("stop_raises", False)  # a `stop` command ends train() through control
        # optimizer=None: the Trainer wraps its optimizer (Accelerate); the
        # recorder picks up whichever optimizer owns the model's parameters.
        self.session = Session(model, None, **kw).start()

    def on_step_end(self, args, state, control, **kwargs):
        s = self.session
        if s is not None and s.surgeon is not None and s.surgeon.stop_requested and not control.should_training_stop:
            s.save_snapshot(s.step_idx - 1)
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.session is not None:
            self.session.close()
            self.session = None

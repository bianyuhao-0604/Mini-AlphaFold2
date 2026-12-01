"""Training loop (design §6/§10): bf16 autocast (fp32 losses), accumulation to effective batch 128,
per-block gradient checkpointing, invalid-batch rejection, ckpt every N samples,
TF32 explicitly disabled (design §12.10)."""
import random

import torch

from .optim import clip_grad, lr_at


def disable_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Trainer:
    def __init__(self, model, cfg_model, train_cfg, data_cfg, device="cuda"):
        from .optim import build_optimizer
        self.model = model.to(device)
        self.device = torch.device(device)
        self.tcfg = train_cfg
        self.dcfg = data_cfg
        self.optimizer = build_optimizer(self.model, train_cfg["lr"])
        self.step = 0
        self.samples_seen = 0
        self.nan_skips = 0
        self.recycle_choices = tuple(train_cfg.get(
            "recycle_train_range", getattr(cfg_model, "recycle_train", (0,))
        ))
        if not self.recycle_choices or any(
            not isinstance(value, int) or value < 0 for value in self.recycle_choices
        ):
            raise ValueError("training recycle range must contain nonnegative integers")
        disable_tf32()

    def lr(self):
        return lr_at(self.step, self.tcfg["lr"], self.tcfg["warmup_steps"],
                     self.tcfg.get("lr_decay_every_samples", 6400000),
                     self.tcfg.get("lr_decay_factor", 0.95), samples_seen=self.samples_seen)

    def train_batch(self, batch, loss_fn):
        """Perform one update for an already collated batch."""
        return self.train_batches([batch], loss_fn)

    def train_batches(self, batches, loss_fn):
        """Accumulate sample-weighted gradients from CPU batches before one update."""
        self.optimizer.zero_grad(set_to_none=True)
        step_frac = self.samples_seen / max(1, self.tcfg["max_samples"])
        samples = sum(batch["res_mask"].shape[0] for batch in batches)
        phys = self.dcfg["dataloader"]["batch_size"]
        total = 0.0
        recycle_iters = random.choice(self.recycle_choices)
        for batch in batches:
            size = batch["res_mask"].shape[0]
            for start in range(0, size, phys):
                end = min(start + phys, size)
                sl = slice(start, end)
                sub = {k: (v[sl].to(self.device, non_blocking=True) if torch.is_tensor(v)
                           else v[sl]) for k, v in batch.items()}
                with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                    enabled=(self.device.type == "cuda")):
                    outputs = self.model(sub, recycle_iters=recycle_iters)
                loss, _ = loss_fn(outputs, sub, step_frac)
                if loss is None or not torch.isfinite(loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.nan_skips += 1
                    return None
                weighted_loss = loss * ((end - start) / samples)
                weighted_loss.backward()
                total += float(weighted_loss.detach())
                del outputs, loss, weighted_loss, sub
        gnorm = clip_grad(self.model, self.tcfg.get("grad_clip_norm", 0.1))
        if not torch.isfinite(gnorm):
            self.optimizer.zero_grad(set_to_none=True)
            self.nan_skips += 1
            return None
        lr = self.lr()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.step()
        self.samples_seen += samples
        self.step += 1
        return {"loss": total, "grad_norm": float(gnorm), "lr": lr,
                "nan_skip_rate": self.nan_skips / max(1, self.step)}

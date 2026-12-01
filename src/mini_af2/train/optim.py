"""Optimizer + schedule (design §6): Adam, warmup, x0.95 per 6.4M samples, grad-norm clip 0.1."""
import torch


def build_optimizer(model, lr):
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))


def lr_at(step, base_lr, warmup, decay_every_samples, decay_factor, eff_batch=128, *, samples_seen=None):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    samples = step * eff_batch if samples_seen is None else samples_seen
    decay = decay_factor ** (samples / decay_every_samples)
    return base_lr * decay


def clip_grad(model, max_norm=0.1):
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

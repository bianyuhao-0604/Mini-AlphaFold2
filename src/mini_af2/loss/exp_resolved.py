"""Experimentally-resolved BCE — truth samples only (design §4.2: distill has no label)."""
import torch


def exp_resolved_loss(logits, resolved, valid):
    """logits (L,2) -> use class-1 logit; resolved/valid (L,)."""
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 1].float(), resolved.float(), weight=valid.float(), reduction="sum") / valid.sum().clamp(min=1e-8)

"""Distogram CE (design §6): pair mask requires both endpoints outside the distill low-confidence set."""
import torch

from .. import constants as C


def true_distogram_bins(cb_dist):
    """cb_dist: (B,L,L) Angstrom -> (B,L,L) int64 bins (parity-gated exact edges)."""
    t = (cb_dist - C.DISTOGRAM_MIN).clamp(0, C.DISTOGRAM_MAX - C.DISTOGRAM_MIN)
    bins = (t / (C.DISTOGRAM_MAX - C.DISTOGRAM_MIN) * C.DISTOGRAM_BINS).long()
    return bins.clamp(max=C.DISTOGRAM_BINS - 1)


def distogram_loss(logits, cb_dist, pair_valid):
    """logits (B,L,L,64); pair_valid (B,L,L) — distill: i!M & j!M; truth: res_mask outer."""
    tgt = true_distogram_bins(cb_dist)
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, C.DISTOGRAM_BINS).float(), tgt.reshape(-1), reduction="none")
    ce = ce.view_as(pair_valid)
    return (ce * pair_valid).sum() / pair_valid.sum().clamp(min=1e-8)

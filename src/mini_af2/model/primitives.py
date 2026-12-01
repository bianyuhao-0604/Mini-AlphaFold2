"""Small tensor helpers: chunked ops, masked softmax, gating (design §5 chunking rules)."""
import torch
import torch.nn.functional as F
from torch import nn


def chunked(fn, leading, chunk, *args, dim=0):
    """Apply fn per-chunk along `dim` of the concatenated leading shape, concat results.

    Bounds the attention logits memory (B,H,L,chunk,L) per design §5/§12.12.
    """
    if chunk is None or chunk <= 0 or leading <= chunk:
        return fn(*args)
    outs = []
    for s in range(0, leading, chunk):
        outs.append(fn(*[a.narrow(dim, s, min(chunk, leading - s)) for a in args]))
    return torch.cat(outs, dim=dim)


def masked_softmax(logits, mask, dim=-1):
    logits = logits.masked_fill(mask.unsqueeze(-1) == 0, torch.finfo(logits.dtype).min)
    return F.softmax(logits, dim=dim)


class GatedLinear(nn.Module):
    """out = W x * sigmoid(G x) (AF2 gating everywhere)."""

    def __init__(self, c_in, c_out, init="linear"):
        super().__init__()
        self.linear = nn.Linear(c_in, c_out, bias=False)
        self.gate = nn.Linear(c_in, c_out, bias=False)
        if init == "zero":
            nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        return self.linear(x) * torch.sigmoid(self.gate(x))


def permute_last_to_dim1(x):
    return x.permute(0, 2, 1, 3)


def robust_mask_sum(mask, dim=None):
    return mask.sum(dim=dim).clamp(min=1e-8)

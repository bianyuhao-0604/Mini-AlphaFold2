"""Evoformer blocks (SI Alg. 8-13 semantics): row/col attention, triangle ops, outer product, transition.

Memory discipline per design §5/§12.12: chunked row-attention over MSA rows, chunked
column-attention over residues, chunked triangle attention over the triangle query axis,
chunked outer product over residue rows.  Extra stack is pair-only chained (design §4.3 note).

All ops are batch-first: leading axis B, residues L, MSA rows S.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .primitives import GatedLinear, chunked, masked_softmax


class TriangleMultiplication(nn.Module):
    """outgoing: x_ij = sum_k a_ik * b_jk ; incoming: x_ij = sum_k a_ki * b_kj (SI Alg. 9/10)."""

    def __init__(self, c_z, outgoing):
        super().__init__()
        self.outgoing = outgoing
        self.norm = nn.LayerNorm(c_z)
        self.left = GatedLinear(c_z, c_z)
        self.right = GatedLinear(c_z, c_z)
        self.out = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z, pair_mask):
        a = self.left(self.norm(z))
        b = self.right(self.norm(z))
        if self.outgoing:
            x = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            x = torch.einsum("bkic,bkjc->bijc", a, b)
        return self.out(x)


class TriangleAttention(nn.Module):
    """starting node: k from (i,k); stopping node: k from (k,j) (SI Alg. 11/12).

    Both variants are expressed as "attention over the key axis" with a fixed outer index and
    chunked over that outer index, bounding logits to (B,chunk,L,L,heads).
    """

    def __init__(self, c_z, heads, stopping=False, chunk=32):
        super().__init__()
        self.h, self.stopping, self.chunk = heads, stopping, chunk
        self.d = c_z // heads
        self.norm = nn.LayerNorm(c_z)
        self.q = nn.Linear(c_z, heads * self.d, bias=False)
        self.k = nn.Linear(c_z, heads * self.d, bias=False)
        self.v = nn.Linear(c_z, heads * self.d, bias=False)
        self.bias = nn.Linear(c_z, heads, bias=False)
        self.out = nn.Linear(heads * self.d, c_z, bias=False)
        self.gate = nn.Linear(c_z, heads * self.d, bias=False)

    def forward(self, z, pair_mask):
        B, L, _, _ = z.shape
        zn = self.norm(z)
        q = self.q(zn).view(B, L, L, self.h, self.d)
        k = self.k(zn).view(B, L, L, self.h, self.d)
        v = self.v(zn).view(B, L, L, self.h, self.d)
        b = self.bias(zn)                                    # (B,i,j,h)
        if self.stopping:
            # outer index j, query i, key k:  q[i,j] -> [j,i], k[k,j] -> [j,k]
            q = q.permute(0, 2, 1, 3, 4)
            k = k.permute(0, 2, 1, 3, 4)
            v = v.permute(0, 2, 1, 3, 4)
            b = b.permute(0, 2, 1, 3)                        # (B,j,k,h)
            m = pair_mask.permute(0, 2, 1)                   # (B,j,k)
        else:
            m = pair_mask                                    # (B,i,k)
        chunk = self.chunk if self.chunk and self.chunk > 0 else L
        outs = []
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            qc = q[:, s:e]                                   # (B,O,Lq,h,d)
            logits = torch.einsum("bolhd,bokhd->bolhk", qc, k[:, s:e]) * (self.d ** -0.5)
            logits = logits + b[:, s:e].permute(0, 1, 3, 2).unsqueeze(2)   # (B,O,1,h,Lk)
            mask = m[:, s:e].unsqueeze(2).unsqueeze(3)       # (B,O,1,1,Lk)
            probs = torch.softmax(
                logits.float().masked_fill(mask == 0, torch.finfo(torch.float32).min), dim=-1).to(q.dtype)
            outs.append(torch.einsum("bolhk,bokhd->bolhd", probs, v[:, s:e]))
        o = torch.cat(outs, dim=1)                           # (B,O,Lq,h,d)  O == j when stopping
        if self.stopping:
            o = o.permute(0, 2, 1, 3, 4)                     # back to (B,i,j,h,d)
        return self.out(o.reshape(B, L, L, self.h * self.d) * torch.sigmoid(self.gate(zn)))


class OuterProductMean(nn.Module):
    """x_ij = Linear_out(sum_s a_si (x) b_sj); chunked over residue rows (memory-safe)."""

    def __init__(self, c_m, c_z, c_hidden, chunk_rows=16):
        super().__init__()
        self.a = nn.Linear(c_m, c_hidden, bias=False)
        self.b = nn.Linear(c_m, c_hidden, bias=False)
        self.out = nn.Linear(c_hidden ** 2, c_z)
        self.chunk_rows = chunk_rows
        self.norm = nn.LayerNorm(c_m)

    def forward(self, msa, msa_mask):
        mask = msa_mask.unsqueeze(-1)
        a = self.a(self.norm(msa)) * mask
        b = self.b(self.norm(msa)) * mask
        B, _S, L, _ = a.shape
        chunk = self.chunk_rows if self.chunk_rows and self.chunk_rows > 0 else L
        parts = []
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            outer = torch.einsum("bsic,bsjd->bijcd", a[:, :, s:e], b).to(torch.float32)
            valid = torch.einsum("bsi,bsj->bij", msa_mask[:, :, s:e], msa_mask) > 0
            parts.append(self.out(outer.reshape(B, e - s, L, -1)) * valid.unsqueeze(-1))
        return torch.cat(parts, dim=1).to(a.dtype)


class Transition(nn.Module):
    def __init__(self, c, factor=1):
        super().__init__()
        self.a = nn.Linear(c, c * factor)
        self.b = nn.Linear(c * factor, c)
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        x = self.norm(x)
        return self.b(F.relu(self.a(x)))


class EvoformerBlock(nn.Module):
    def __init__(self, cfg, extra=False, chunk_tri=32):
        super().__init__()
        self.row_attn = MSARowAttentionWithPairBias(cfg.c_m, cfg.c_z, cfg.msa_heads, cfg.chunk_row)
        self.col_attn = MSAColumnAttention(cfg.c_m, cfg.msa_heads, cfg.chunk_col)
        self.tri_out = TriangleMultiplication(cfg.c_z, outgoing=True)
        self.tri_in = TriangleMultiplication(cfg.c_z, outgoing=False)
        self.tri_attn_start = TriangleAttention(cfg.c_z, cfg.tri_heads, stopping=False, chunk=chunk_tri)
        self.tri_attn_stop = TriangleAttention(cfg.c_z, cfg.tri_heads, stopping=True, chunk=chunk_tri)
        self.outer = OuterProductMean(cfg.c_m, cfg.c_z, cfg.outer_hidden, cfg.chunk_outer)
        self.msa_transition = Transition(cfg.c_m, cfg.transition_factor)
        self.pair_transition = Transition(cfg.c_z, cfg.transition_factor)

    def forward(self, msa, pair, msa_mask, pair_mask):
        msa = msa + self.row_attn(msa, pair, msa_mask)
        msa = msa + self.col_attn(msa, msa_mask)
        pair = pair + self.tri_out(pair, pair_mask)
        pair = pair + self.tri_in(pair, pair_mask)
        pair = pair + self.tri_attn_start(pair, pair_mask)
        pair = pair + self.tri_attn_stop(pair, pair_mask)
        pair = pair + self.outer(msa, msa_mask)
        msa = msa + self.msa_transition(msa)
        pair = pair + self.pair_transition(pair)
        return msa, pair


class MSARowAttentionWithPairBias(nn.Module):
    """Row attention over residues with pair bias (SI Alg. 8); chunked over MSA rows."""

    def __init__(self, c_m, c_z, heads, chunk):
        super().__init__()
        self.h, self.chunk = heads, chunk
        self.d = c_m // heads
        self.norm = nn.LayerNorm(c_m)
        self.q = nn.Linear(c_m, heads * self.d, bias=False)
        self.k = nn.Linear(c_m, heads * self.d, bias=False)
        self.v = nn.Linear(c_m, heads * self.d, bias=False)
        self.bias = nn.Linear(c_z, heads, bias=False)
        self.out = nn.Linear(heads * self.d, c_m, bias=False)
        self.gate = nn.Linear(c_m, heads * self.d, bias=False)

    def forward(self, msa, pair, msa_mask):
        B, S, L, _ = msa.shape
        n = self.norm(msa)
        pair_bias = self.bias(pair).permute(0, 3, 1, 2).unsqueeze(1)          # (B,1,H,L_i,L_j)

        def fn(msa_chunk, mask_chunk):
            S_c = msa_chunk.shape[1]
            q = self.q(msa_chunk).view(B, S_c, L, self.h, self.d).permute(0, 1, 3, 2, 4)  # (B,Sc,H,L,D)
            k = self.k(msa_chunk).view(B, S_c, L, self.h, self.d).permute(0, 1, 3, 2, 4)
            v = self.v(msa_chunk).view(B, S_c, L, self.h, self.d).permute(0, 1, 3, 2, 4)
            logits = torch.einsum("bshld,bshkd->bshlk", q, k) * (self.d ** -0.5) \
                + pair_bias                                                   # (B,Sc,H,L,L)
            probs = masked_softmax(logits.float(),
                                   mask_chunk.unsqueeze(2),                  # (B,Sc,1,L) over key residues
                                   dim=-1).to(q.dtype)
            return torch.einsum("bshlk,bshkd->bshld", probs, v)              # (B,Sc,H,L,D)
        out = chunked(fn, S, self.chunk, msa, msa_mask, dim=1)               # (B,S,H,L,D)
        out = out.permute(0, 1, 3, 2, 4).reshape(B, S, L, self.h * self.d)
        return self.out(out * torch.sigmoid(self.gate(n)))


class MSAColumnAttention(nn.Module):
    """Column attention over MSA rows (SI Alg. 8b twin); chunked over residues."""

    def __init__(self, c_m, heads, chunk):
        super().__init__()
        self.h, self.chunk = heads, chunk
        self.d = c_m // heads
        self.norm = nn.LayerNorm(c_m)
        self.q = nn.Linear(c_m, heads * self.d, bias=False)
        self.k = nn.Linear(c_m, heads * self.d, bias=False)
        self.v = nn.Linear(c_m, heads * self.d, bias=False)
        self.out = nn.Linear(heads * self.d, c_m, bias=False)
        self.gate = nn.Linear(c_m, heads * self.d, bias=False)

    def forward(self, msa, msa_mask):
        B, S, L, _ = msa.shape
        n = self.norm(msa)
        mt = n.permute(0, 2, 1, 3)                                           # (B,L,S,C)
        kmask = (msa_mask.sum(-1) > 0).float().view(B, 1, 1, 1, S)           # key rows (MSA) validity

        def fn(mt_chunk):
            L_c = mt_chunk.shape[1]
            q = self.q(mt_chunk).view(B, L_c, S, self.h, self.d).permute(0, 1, 3, 2, 4)  # (B,Lc,H,S,D)
            k = self.k(mt_chunk).view(B, L_c, S, self.h, self.d).permute(0, 1, 3, 2, 4)
            v = self.v(mt_chunk).view(B, L_c, S, self.h, self.d).permute(0, 1, 3, 2, 4)
            logits = torch.einsum("blhsd,blhtd->blhst", q, k) * (self.d ** -0.5)          # (B,Lc,H,S,S)
            probs = torch.softmax(
                logits.float().masked_fill(kmask == 0, torch.finfo(torch.float32).min), dim=-1).to(q.dtype)
            return torch.einsum("blhst,blhtd->blhsd", probs, v).permute(0, 1, 3, 2, 4)   # (B,Lc,S,H,D)
        out = chunked(fn, L, self.chunk, mt, dim=1)                           # (B,L,S,H,D)
        out = out.permute(0, 2, 1, 3, 4).reshape(B, S, L, self.h * self.d)
        return self.out(out * torch.sigmoid(self.gate(n)))


class ExtraStack(nn.Module):
    """Pair-only chain: same input extra-MSA each block, only pair accumulates (design §4.3 note)."""

    def __init__(self, cfg):
        super().__init__()
        self.grad_ckpt = cfg.grad_ckpt
        self.blocks = nn.ModuleList([EvoformerBlock(cfg, extra=True, chunk_tri=cfg.chunk_tri)
                                     for _ in range(cfg.extra_blocks)])

    def forward(self, extra_msa, pair, msa_mask, pair_mask):
        for blk in self.blocks:
            if self.training and self.grad_ckpt and torch.is_grad_enabled():
                _, pair = checkpoint(blk, extra_msa, pair, msa_mask, pair_mask, use_reentrant=False)
            else:
                _, pair = blk(extra_msa, pair, msa_mask, pair_mask)
        return pair

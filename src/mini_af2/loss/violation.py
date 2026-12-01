"""Backbone-only violation (registered simplification until openfold constants sync):
C-N bond, CA-C-N / C-N-CA angles, CA clash.  Weight ramps 0 -> 1.0 from 60% steps (design §6)."""
import torch

from .. import constants as K


def violation_loss(coords, res_mask, n_res):
    """coords: (L,4,3) predicted backbone (N,CA,C,O); returns scalar over valid pairs."""
    L = coords.shape[0]
    if L < 2 or n_res < 2:
        return coords.new_zeros(())
    N, CA, Cc = coords[:n_res, 0], coords[:n_res, 1], coords[:n_res, 2]
    bond = (N[1:] - Cc[:-1]).norm(dim=-1)                                   # C_i - N_{i+1}
    v_bond = (bond - K.IDEAL_CN_BOND) ** 2
    def angle(a, b, c):
        u, v = b - a, c - b
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp(min=1e-8)
        return torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
    ang1 = angle(CA[:-1], Cc[:-1], N[1:])                                   # CA-C-N
    ang2 = angle(Cc[:-1], N[1:], CA[1:])                                    # C-N-CA
    v_ang = (ang1 - K.IDEAL_CACN_ANGLE) ** 2 + (ang2 - K.IDEAL_CNCA_ANGLE) ** 2
    d = torch.cdist(CA, CA)
    eye = torch.eye(min(n_res, L), device=coords.device).bool()
    clash = torch.relu(K.CLASH_MIN_DIST - d).masked_fill(eye, 0) ** 2
    m = res_mask[:n_res]
    pair_m = m[:, None] * m[None, :]
    adjacent = m[:-1] * m[1:]
    bonded = ((v_bond + v_ang) * adjacent).sum() / adjacent.sum().clamp(min=1e-8)
    total = bonded + (clash * pair_m).sum() / pair_m.sum().clamp(min=1e-8)
    return total


def violation_weight(step, total_steps, start_frac=0.6, final=1.0):
    frac = step / max(1, total_steps)
    if frac <= start_frac:
        return 0.0
    return final * min(1.0, (frac - start_frac) / max(1e-8, 1 - start_frac))

"""FAPE (SI Alg. 21 semantics): per-residue-frame alignment error, clamp 10A (design §6).

Distill masking: teacher pLDDT<50 residues removed per-residue (pairs need both endpoints valid).
x_local = R_i^T (x_j - t_i) with R columns [e1,e2,e3] (rigids.py convention).
"""
import torch


def fape(pred_rigid, true_rigid, pred_bb, true_bb, bb_mask, pair_valid, clamp=10.0):
    """Frames and backbone coordinates, with residue or per-atom masks on the point axis."""
    Rp, tp = pred_rigid
    Rt, tt = true_rigid
    if Rp.ndim == 3:
        Rp, tp = Rp.unsqueeze(0), tp.unsqueeze(0)
    if Rt.ndim == 3:
        Rt, tt = Rt.unsqueeze(0), tt.unsqueeze(0)
    if pred_bb.dim() == 3:                                  # tolerate unbatched (L,4,3) callers
        pred_bb = pred_bb.unsqueeze(0)
    if true_bb.dim() == 3:
        true_bb = true_bb.unsqueeze(0)
    d_p = pred_bb.unsqueeze(1) - tp.unsqueeze(2).unsqueeze(3)               # (B,Li,Lj,4,3)
    x_pred = torch.einsum("biac,bijpa->bijpc", Rp, d_p)                    # R^T d (columns conv)
    d_t = true_bb.unsqueeze(1) - tt.unsqueeze(2).unsqueeze(3)
    x_true = torch.einsum("biac,bijpa->bijpc", Rt, d_t)
    err = torch.sqrt(((x_pred - x_true) ** 2).sum(-1) + 1e-12).clamp(max=clamp)
    if pair_valid.ndim == 2:
        pair_valid = pair_valid.unsqueeze(0)
        bb_mask = bb_mask.unsqueeze(0)
    if bb_mask.shape == pred_bb.shape[:2]:
        bb_mask = bb_mask.unsqueeze(-1)
    elif bb_mask.shape == pred_bb.shape[1:3]:
        bb_mask = bb_mask.unsqueeze(0)
    elif bb_mask.ndim == 1:
        bb_mask = bb_mask[None, :, None]
    mask = (pair_valid.unsqueeze(-1) * bb_mask.unsqueeze(1)).expand_as(err)
    return (err * mask).sum() / mask.sum().clamp(min=1e-8)

"""lDDT-Ca (design §8): CA-only, 15A reference neighborhood, 0.5/1/2/4 thresholds.

Pure-python twin included for tests; torch version used in eval/confidence.
"""
from .. import constants as C


def lddt_ca_per_residue(pred_ca, true_ca, true_mask, radius=C.LDDT_RADIUS, thresholds=C.LDDT_THRESHOLDS):
    """pred/true ca: (L,3); returns per-residue lddt in [0,1] and validity mask."""
    import torch
    L = true_ca.shape[0]
    d_true = torch.cdist(true_ca, true_ca)
    neigh = (d_true < radius) & (~torch.eye(L, device=d_true.device).bool())
    neigh = neigh * true_mask[:, None].bool() * true_mask[None, :].bool()
    has_neigh = neigh.any(-1)
    d_pred = torch.cdist(pred_ca, pred_ca)
    diffs = (d_pred - d_true).abs()
    preserved = torch.zeros_like(d_true)
    for threshold in thresholds:
        preserved += diffs < threshold
    preserved = preserved * neigh.float()
    counts = neigh.float().sum(-1)
    lddt = preserved.sum(-1) / (len(thresholds) * counts.clamp(min=1.0))
    return lddt * has_neigh.float(), has_neigh.float()


def lddt_pure_python(pred, true, mask):
    """Reference twin for tests (small L only)."""
    L = len(true)
    def dist(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
    out = []
    for i in range(L):
        neigh = [j for j in range(L)
                 if mask[i] and j != i and mask[j] and dist(true[i], true[j]) < C.LDDT_RADIUS]
        if not neigh:
            out.append(0.0); continue
        s = 0.0
        for j in neigh:
            d = dist(pred[i], pred[j]) - dist(true[i], true[j])
            s += sum(1 for t in C.LDDT_THRESHOLDS if abs(d) < t) / len(C.LDDT_THRESHOLDS)
        out.append(s / len(neigh))
    return out

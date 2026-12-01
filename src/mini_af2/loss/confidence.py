"""L_conf (design v2.4 dual-candidate; v2.4 review: truth samples always candidate A).

Candidate A: stop-gradient computed lDDT-Ca (C-alpha, 15A, 0.5/1/2/4 thresholds, per-residue
neighborhood) -> 100 x lDDT -> 50-bin hard CE.  Candidate B (teacher pLDDT soft-label) applies
to distill samples only; truth samples keep A or are masked entirely (registered choice).
"""
import torch

from .. import constants as C
from ..eval.lddt import lddt_ca_per_residue


def discretize(conf_0_100):
    b = (conf_0_100 / 100.0 * C.PLDDT_BINS).long()
    return b.clamp(0, C.PLDDT_BINS - 1)


def conf_loss(logits, pred_ca, ref_ca, ref_mask, candidate="A", teacher_plddt=None):
    """logits (L,50); pred/ref ca (L,3); ref_mask (L,)."""
    if candidate == "B" and teacher_plddt is not None:
        target = discretize(teacher_plddt.detach())
        valid = ref_mask
    else:
        lddt, has_neigh = lddt_ca_per_residue(pred_ca, ref_ca, ref_mask)
        target = discretize(100.0 * lddt.detach())          # stop-gradient + x100 scale (review-4 #4)
        valid = ref_mask * has_neigh.to(ref_mask.dtype)
    ce = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
    return (ce * valid).sum() / valid.sum().clamp(min=1e-8)

"""Per-sample total loss (design S6): weighted terms + sample-type indicators + NaN guard.

v2.4 semantics: truth samples always use L_conf candidate A; distill samples use the M2-decided
candidate (config loss.conf.candidate); distill masking M = teacher pLDDT<50 applied to
FAPE/L_aux/distogram(per-pair)/violation(per-residue); exp_resolved truth-only.
"""
import torch

from . import distogram as dist_mod
from . import exp_resolved as er_mod
from . import masked_msa as msa_mod
from . import violation as vio_mod
from .confidence import conf_loss
from .fape import fape


def _gt_frames(coords_bb):
    from ..model.rigids import rigid_from_3_points
    return rigid_from_3_points(coords_bb[:, 0], coords_bb[:, 1], coords_bb[:, 2])


def _pred_backbone(pred_frames, dev):
    """Registered mini simplification: N/CA/C/O placed from the final rigid frame.

    Accepts (B,L,3,3)/(B,L,3) frames or unbatched (L,3,3)/(L,3) and returns (B,L,4,3)/(L,4,3).
    """
    R, t = pred_frames
    squeeze = R.dim() == 3
    if squeeze:
        R, t = R.unsqueeze(0), t.unsqueeze(0)
    axis = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                        device=dev, dtype=R.dtype)
    out = torch.einsum("biaj,pj->bipa", R, axis) + t.unsqueeze(2)
    return out[0] if squeeze else out


def total_loss_b(outputs, batch, b, cfg, loss_cfg, step_frac):
    """Loss for sample b of a collated batch.  Returns (loss|None, terms)."""
    dev = outputs["distogram"].device
    n_res = int(batch["n_res"][b])
    res_mask = batch["res_mask"][b].to(dev)
    rm = res_mask[:n_res]
    bb_mask = batch["bb_mask"][b, :n_res].to(dev)
    is_truth = bool(batch["is_truth"][b])
    coords_bb = batch["coords_bb"][b, :n_res].to(dev)
    teacher_plddt = batch["teacher_plddt"][b, :n_res].to(dev)
    res_valid = rm if is_truth else rm * (teacher_plddt >= float(loss_cfg.get("mask_threshold", 50.0)))
    frame_valid = res_valid * bb_mask[:, :3].bool().all(-1)
    ca_valid = res_valid * bb_mask[:, 1]
    pair_valid = ca_valid[:, None] * ca_valid[None, :]
    fape_valid = frame_valid[:, None] * res_valid[None, :]
    gt_frames = _gt_frames(coords_bb)
    pred_frames = tuple(frame[b, :n_res].float() for frame in outputs["rigid_final"])
    pred_bb = _pred_backbone(pred_frames, dev)
    ca_pred = pred_frames[1]
    ca_true = coords_bb[:, 1]
    terms = {}
    terms["fape"] = fape(
        (pred_frames[0].unsqueeze(0), pred_frames[1].unsqueeze(0)),
        (gt_frames[0].unsqueeze(0), gt_frames[1].unsqueeze(0)),
        pred_bb.unsqueeze(0), coords_bb.unsqueeze(0), bb_mask.unsqueeze(0),
        fape_valid.unsqueeze(0), clamp=loss_cfg["fape_clamp"])
    terms["dist"] = dist_mod.distogram_loss(outputs["distogram"][b, :n_res, :n_res],
                                            torch.cdist(ca_true, ca_true), pair_valid)
    r_idx = int(outputs.get("variant_idx", 0))
    bert_mask = batch.get("msa_bert_mask")
    terms["masked_msa"] = coords_bb.new_zeros(()) if bert_mask is None else msa_mod.masked_msa_loss(
        outputs["masked_msa"][b, :, :n_res], batch["msa_classes"][b, r_idx, :, :n_res],
        bert_mask[b, r_idx, :, :n_res])
    cand = "A" if is_truth else loss_cfg["conf"]["candidate"]
    terms["conf"] = conf_loss(outputs["plddt"][b, :n_res], ca_pred, ca_true, ca_valid,
                              candidate=cand, teacher_plddt=teacher_plddt)
    if is_truth:
        resolved = batch.get("resolved")
        resolved = resolved[b, :n_res].to(dev) if resolved is not None else (bb_mask.sum(-1) > 0).float()
        terms["exp_resolved"] = er_mod.exp_resolved_loss(outputs["exp_resolved"][b, :n_res], resolved, res_valid)
    else:
        terms["exp_resolved"] = coords_bb.new_zeros(())
    w_vio = 0.0 if not loss_cfg.get("violation_ramp", True) else min(
        1.0, max(0.0, (step_frac - loss_cfg["violation_ramp_start_frac"]) / max(1e-8, 1 - loss_cfg["violation_ramp_start_frac"])))
    terms["violation"] = vio_mod.violation_loss(pred_bb, ca_valid, n_res)
    from ..model.rigids import rot_geodesic_angle
    ang = rot_geodesic_angle(pred_frames[0], gt_frames[0])
    terms["aux"] = (ang * frame_valid).sum() / frame_valid.sum().clamp(min=1)
    weights = {"fape": loss_cfg["fape_weight"], "dist": loss_cfg["dist_weight"],
               "masked_msa": loss_cfg["masked_msa_weight"], "conf": loss_cfg["conf_weight"],
               "exp_resolved": loss_cfg["exp_resolved_weight"] * (1.0 if is_truth else 0.0),
               "violation": loss_cfg["violation_weight"] * w_vio, "aux": loss_cfg["aux_weight"]}
    total = sum(weights[k] * terms[k] for k in ("fape", "dist", "masked_msa", "conf",
                                                "exp_resolved", "violation", "aux"))
    if not torch.isfinite(total):
        return None, terms
    return total, terms

"""Online feature assembly (torch): crop -> per-recycle cluster variants -> model batch dict.

Design doc v2.4 §4.3: offline L0/L1 provide raw MSA + fp16 structures; this module assembles
only 128+256 rows x crop on the fly and emits `recycle_variants` feature stacks consumed by
the model's recycling loop.  All masks ride along (distill pLDDT<50 mask -> structure losses).
"""
import torch


def crop_slice(seq_len, crop, rng=None, train=True):
    if seq_len <= crop:
        return (0, seq_len)
    if train:
        start = torch.randint(0, seq_len - crop + 1, (1,)).item()
    else:
        start = (seq_len - crop) // 2
    return (start, start + crop)


def seqs_to_tensor(seqs, cls_map):
    """List[gapped str] -> (S, L) uint8 class tensor (22 classes)."""
    from .. import constants as C
    t = torch.full((len(seqs), max(len(s) for s in seqs)), C.MSA_CLS["-"], dtype=torch.uint8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            t[i, j] = C.MSA_CLS.get(ch.upper(), C.MSA_CLS["X"]) if ch != "-" else C.MSA_CLS["-"]
    return t


def one_hot(idx, n):
    return torch.nn.functional.one_hot(idx.long(), n).float()


def deletion_mean_feats(del_means):
    """(S, L) mean-insertion-lengths -> 2-channel feature (mean, clipped mean) [parity-gated]."""
    d = torch.as_tensor(del_means, dtype=torch.float32)
    return torch.stack([d, d.clamp(max=15.0) / 15.0], dim=-1)


def build_batch(sample, model_cfg, data_cfg, variant_seeds, train=True, bert_mask_rate=0.15):
    """sample: dict(msa_seqs, del_means, aatype, coords_bb (L,4,3), mask_bb (L,4), is_truth,
                   teacher_plddt (L,) or None, sample_id).  Returns dict of tensors."""
    from .. import constants as C
    seqs = sample["msa_seqs"]
    target = int(data_cfg["pipeline"]["crop_train"] if train else data_cfg["pipeline"]["crop_eval"])
    cs = crop_slice(len(seqs[0]), target, train=train)
    crops = [s[cs[0]:cs[1]].ljust(target, "-") for s in seqs]
    crop_len = target

    variants = []
    for seed in variant_seeds:
        from . import msa_sampling as M
        v = M.sample_msa_variant(crops, (0, crop_len), data_cfg["pipeline"]["nclust"],
                                 data_cfg["pipeline"]["nextra"], seed,
                                 threshold=data_cfg.get("cluster_agreement", 0.62))
        cluster_rows = v["centers"]
        extra_rows = v["extra"]
        pad_c = M.pad_plan(len(cluster_rows), data_cfg["pipeline"]["nclust"])
        pad_e = M.pad_plan(len(extra_rows), data_cfg["pipeline"]["nextra"])
        cluster_rows = (cluster_rows + [0] * pad_c)[: data_cfg["pipeline"]["nclust"]]
        extra_rows = (extra_rows + [0] * pad_e)[: data_cfg["pipeline"]["nextra"]]
        variants.append({"cluster": cluster_rows, "extra": extra_rows, "members": v["members"],
                         "n_cluster": len(cluster_rows) - pad_c, "n_extra": len(extra_rows) - pad_e})

    cls = seqs_to_tensor(crops, C.MSA_CLS)                              # (S, Lc)
    oh = one_hot(cls, 22)
    rows_dm = []
    for r in range(len(crops)):
        d = list(sample["del_means"][r][cs[0]:cs[1]]) if r < len(sample["del_means"]) else []
        rows_dm.append(d + [0] * max(0, target - len(d)))
    dmean = deletion_mean_feats(rows_dm)

    cl_stacks, ex_stacks, masks, extra_masks = [], [], [], []
    from . import msa_sampling as M
    for v in variants:
        c_rows, e_rows = v["cluster"], v["extra"]
        c_oh = oh[c_rows]                                               # (128, Lc, 22)
        e_oh = oh[e_rows]
        # cluster profile per center over members
        prof = torch.zeros(len(c_rows), crop_len, 22)
        for ci, rows in v["members"].items():
            prof[ci] = oh[rows].mean(dim=0)
        c_del = dmean[c_rows]
        c_feat = torch.cat([c_oh, prof, c_del], dim=-1)                 # (128, Lc, 46)
        e_del = dmean[e_rows]
        e_feat = torch.cat([e_oh, e_del], dim=-1)                       # (256, Lc, 24)
        cl_stacks.append(c_feat)
        ex_stacks.append(e_feat)
        masks.append(torch.arange(len(c_rows)) < v["n_cluster"])
        extra_masks.append(torch.arange(len(e_rows)) < v["n_extra"])
    aatype = torch.as_tensor(sample["aatype"], dtype=torch.long)[cs[0]:cs[1]]
    coords = torch.as_tensor(sample["coords_bb"], dtype=torch.float32)[cs[0]:cs[1]]
    bb_mask = torch.as_tensor(sample["mask_bb"], dtype=torch.float32)[cs[0]:cs[1]]
    is_truth = torch.tensor(bool(sample.get("is_truth", False)))
    pl = sample.get("teacher_plddt") or [100.0] * crop_len
    plddt = torch.as_tensor(pl, dtype=torch.float32)[cs[0]:cs[1]]
    n_res = aatype.shape[0]
    res_mask = (torch.arange(crop_len) < n_res).float()
    pad = lambda x, fill: torch.nn.functional.pad(x, (0, crop_len - x.shape[0])) if x.shape[0] < crop_len else x
    aatype = pad(aatype, 0)
    coords = torch.nn.functional.pad(coords, (0, 0, 0, 0, 0, crop_len - coords.shape[0]))
    bb_mask = torch.nn.functional.pad(bb_mask, (0, 0, 0, crop_len - bb_mask.shape[0]))
    plddt = pad(plddt, 100.0)
    resolved = (bb_mask.sum(-1) > 0).float()
    msa_classes = torch.stack([one_hot(cls[r], 22).argmax(-1) for r in
                               [v["cluster"] for v in variants]]).long()  # (R,128,Lc) target classes
    cluster_mask = torch.stack(masks).unsqueeze(-1).float() * res_mask
    cluster_feat = torch.stack(cl_stacks)
    bert_mask = torch.zeros_like(cluster_mask, dtype=torch.bool)
    if train and bert_mask_rate:
        bert_mask = (torch.rand(cluster_mask.shape) < bert_mask_rate) & cluster_mask.bool()
        # Hide both the residue and the cluster profile at supervised positions.
        cluster_feat[..., :44].masked_fill_(bert_mask.unsqueeze(-1), 0)
    return {
        "cluster_feat": cluster_feat,                    # (R, 128, Lc, 46)
        "extra_feat": torch.stack(ex_stacks),            # (R, 256, Lc, 24)
        "cluster_mask": cluster_mask,
        "msa_bert_mask": bert_mask,
        "extra_mask": torch.stack(extra_masks).unsqueeze(-1).float() * res_mask,
        "res_mask": res_mask.float(),                    # (Lc,)
        "aatype": aatype,                                # (n_res,)
        "coords_bb": coords, "bb_mask": bb_mask,
        "residue_index": torch.arange(crop_len),
        "is_truth": is_truth,
        "teacher_plddt": plddt,
        "n_res": n_res,
        "crop_len": crop_len,
        "sample_id": sample.get("sample_id", ""),
        "msa_classes": msa_classes,
        "resolved": resolved,
    }

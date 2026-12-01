"""Full mini-af2 forward: embedder -> extra stack -> main stack -> structure module -> heads.

Recycling loop consumes per-recycle feature variants from the dataloader (design §3).
All tensors carry a leading batch axis B; the dataloader collate supplies it.  Inference packs a
single sample into a batch of one (see infer/pipeline.py).
bf16 autocast is applied by the training loop, never inside (losses stay fp32).
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .embedders import InputEmbedder, RecyclingEmbedder, initial_prev
from .evoformer import EvoformerBlock, ExtraStack
from .heads import Heads
from .structure import StructureModule


class MiniAF2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.input_embedder = InputEmbedder(cfg.c_s, cfg.c_z, cfg.c_m)
        self.recycling_embedder = RecyclingEmbedder(cfg.c_s, cfg.c_z, cfg.distogram_bins)
        self.extra = ExtraStack(cfg)
        self.main = nn.ModuleList([EvoformerBlock(cfg, chunk_tri=cfg.chunk_tri) for _ in range(cfg.main_blocks)])
        self.structure = StructureModule(cfg)
        self.heads = Heads(cfg)

    def forward(self, batch, recycle_iters=None):
        cfg = self.cfg
        device = batch["cluster_feat"].device
        iters = self.cfg.recycle_infer if recycle_iters is None else recycle_iters
        R = min(iters + 1, batch["cluster_feat"].shape[1])
        single, pair = self.input_embedder(batch)
        prev = initial_prev(batch, cfg.distogram_bins, device)
        outputs = None
        res_mask = batch["res_mask"]
        pair_mask = res_mask[:, :, None] * res_mask[:, None, :]
        extra_mask = batch.get("extra_mask")
        for r in range(R):
            c_feat = batch["cluster_feat"][:, r].to(single.dtype)            # (B,128,L,46)
            e_feat = batch["extra_feat"][:, r].to(single.dtype)              # (B,256,L,24)
            m_mask = batch["cluster_mask"][:, r].to(single.dtype)            # (B,128,L)
            msa_c = self.input_embedder.msa_cluster(c_feat)
            msa_e = self.input_embedder.msa_extra(e_feat)
            single, pair = self.recycling_embedder(batch, single, pair, prev)
            e_mask = extra_mask[:, r] if extra_mask is not None else torch.ones_like(e_feat[..., 0])
            pair = self.extra(msa_e.to(single.dtype), pair, e_mask.to(single.dtype), pair_mask)
            for blk in self.main:
                if self.training and cfg.grad_ckpt and torch.is_grad_enabled():
                    msa_c, pair = checkpoint(blk, msa_c, pair, m_mask, pair_mask, use_reentrant=False)
                else:
                    msa_c, pair = blk(msa_c, pair, m_mask, pair_mask)
            rigid_out, rigid_final, s_final = self.structure(single, pair, res_mask)
            outputs = self.heads(s_final, pair, msa_c)
            pseudo_beta = rigid_final[1]                                     # CA-as-pseudo-beta until CB path synced
            prev = {"pseudo_beta": pseudo_beta,
                    "distogram": outputs["distogram"],
                    "plddt": outputs["plddt"].softmax(-1)
                             @ torch.linspace(0, 100, cfg.plddt_bins, device=device)}
        outputs["rigid_final"] = rigid_final
        outputs["rigid_out"] = rigid_out
        outputs["single"] = s_final
        outputs["pair"] = pair
        outputs["msa"] = msa_c
        outputs["variant_idx"] = R - 1
        return outputs

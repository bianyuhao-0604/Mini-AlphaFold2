"""IPA structure module (SI Alg. 17 semantics, mini dims).

Invariant point attention: scalar logits q_i.k_j (+pair bias) and point logits
-0.5 w_h |T_i p_i^q - T_j p_j^k|^2; aggregated point values are expressed in the query frame.
Backbone frames composed sequentially from per-head rigid updates
(head-combine is a registered mini simplification).  Sidechain rebuild from torsions
is gated on openfold constants sync (README scope note).
"""
import torch
from torch import nn

from .primitives import GatedLinear
from .rigids import quat_to_rot


def _to_local(R, t, points):
    return torch.einsum("biac,bihpa->bihpc", R, points - t[:, :, None, None])


def _to_global(R, t, x_loc):
    return torch.einsum("biac,bihpc->bihpa", R, x_loc) + t.unsqueeze(2).unsqueeze(2)


class InvariantPointAttention(nn.Module):
    def __init__(self, c_s, c_z, heads, scalar_dim, qk_points, value_points):
        super().__init__()
        self.h, self.sd, self.qkp, self.vpp = heads, scalar_dim, qk_points, value_points
        self.q_s = nn.Linear(c_s, heads * scalar_dim, bias=False)
        self.k_s = nn.Linear(c_s, heads * scalar_dim, bias=False)
        self.v_s = nn.Linear(c_s, heads * scalar_dim, bias=False)
        self.q_p = nn.Linear(c_s, heads * qk_points * 3, bias=False)
        self.k_p = nn.Linear(c_s, heads * qk_points * 3, bias=False)
        self.v_p = nn.Linear(c_s, heads * value_points * 3, bias=False)
        self.v_gate = nn.Linear(c_s, heads * value_points, bias=False)
        self.bias = nn.Linear(c_z, heads, bias=False)
        self.w_dist = nn.Parameter(torch.ones(heads))
        self.soft_scale = 20.0
        self.s_out = nn.Linear(heads * scalar_dim, c_s, bias=False)
        self.p_out = nn.Linear(heads * value_points * 3, c_s, bias=False)

    def forward(self, s, z, rigids, mask):
        B, L, _ = s.shape
        R, t = rigids
        q_s = self.q_s(s).view(B, L, self.h, self.sd)
        k_s = self.k_s(s).view(B, L, self.h, self.sd)
        v_s = self.v_s(s).view(B, L, self.h, self.sd)
        q_p = self.q_p(s).view(B, L, self.h, self.qkp, 3)
        k_p = self.k_p(s).view(B, L, self.h, self.qkp, 3)
        v_p = self.v_p(s).view(B, L, self.h, self.vpp, 3)
        v_p = torch.sigmoid(self.v_gate(s).view(B, L, self.h, self.vpp, 1)) * v_p
        q_global = _to_global(R, t, q_p)
        k_global = _to_global(R, t, k_p)
        v_global = _to_global(R, t, v_p)
        dist2 = (q_global[:, :, None].float() - k_global[:, None].float()).square().sum(-1)
        pt_logits = (-0.5 * self.w_dist.view(1, 1, 1, -1, 1) * dist2).sum(-1)      # (B,Li,Lj,h)
        scalar_logits = torch.einsum("bihd,bjhd->bhij", q_s, k_s) * (self.sd ** -0.5)
        bias = self.bias(z).permute(0, 3, 1, 2)
        logits = (scalar_logits + bias + pt_logits.permute(0, 3, 1, 2)) * self.soft_scale
        key_mask = mask[:, None, None, :].bool()
        probs = torch.softmax(logits.float().masked_fill(~key_mask, -1e9), dim=-1) * key_mask
        probs = probs.to(s.dtype)
        o_s = torch.einsum("bhij,bjhd->bihd", probs, v_s).reshape(B, L, self.h * self.sd)
        o_p_global = torch.einsum("bhij,bjhpd->bihpd", probs, v_global)
        o_p_local = _to_local(R, t, o_p_global)
        out = self.s_out(o_s) + self.p_out(o_p_local.reshape(B, L, -1))
        return out * mask.unsqueeze(-1)


class IPABlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ipa = InvariantPointAttention(cfg.c_s, cfg.c_z, cfg.ipa_heads, cfg.ipa_scalar_dim,
                                           cfg.qk_points, cfg.value_points)
        self.s_norm = nn.LayerNorm(cfg.c_s)
        self.transition = nn.Sequential(nn.LayerNorm(cfg.c_s), nn.Linear(cfg.c_s, cfg.c_s),
                                        nn.ReLU(), nn.Linear(cfg.c_s, cfg.c_s))
        self.ipa_heads = cfg.ipa_heads
        self.rigid = nn.Linear(cfg.c_s, cfg.ipa_heads * 7)
        self.head_mix = nn.Linear(cfg.c_s, cfg.ipa_heads)
        self.s_in = GatedLinear(cfg.c_s, cfg.c_s, init="zero")
        self.pair_in = nn.Linear(cfg.c_z, cfg.c_s, bias=False)

    def forward(self, s, z, rigids, res_mask):
        B, L, _ = s.shape
        z_diag = torch.diagonal(z, dim1=1, dim2=2).permute(0, 2, 1)   # (B,L,c_z)
        s = s + self.s_in(self.s_norm(s)) + self.pair_in(z_diag)
        s = s + self.ipa(self.s_norm(s), z, rigids, res_mask)
        s = s + self.transition(self.s_norm(s))
        upd = self.rigid(self.s_norm(s))
        h = self.ipa_heads
        quat = upd[..., : h * 4].view(B, L, h, 4)
        trn = upd[..., h * 4: h * 7].view(B, L, h, 3)
        w = torch.softmax(self.head_mix(self.s_norm(s)), dim=-1).view(B, L, h, 1)
        dR = quat_to_rot((quat * w).sum(2))                           # registered head-combine simplification
        dt = (trn * w).sum(2)
        return s, (dR, dt)


class StructureModule(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([IPABlock(cfg) for _ in range(cfg.ipa_blocks)])
        self.s_norm = nn.LayerNorm(cfg.c_s)
        self.quat = nn.Linear(cfg.c_s, 4)
        self.trans = nn.Linear(cfg.c_s, 3)
        for m in (self.quat, self.trans):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, s, z, res_mask):
        B, L, _ = s.shape
        device = s.device
        R = torch.eye(3, device=device, dtype=s.dtype).expand(B, L, 3, 3).contiguous()
        t = torch.zeros(B, L, 3, device=device, dtype=s.dtype)
        for blk in self.blocks:
            s, (dR, dt) = blk(s, z, (R, t), res_mask)
            R = R @ dR
            t = t + torch.einsum("biac,bic->bia", R, dt)
        rigid_out = (R, t)
        s = self.s_norm(s)
        rigid_final = (quat_to_rot(self.quat(s)), t + self.trans(s))
        return rigid_out, rigid_final, s

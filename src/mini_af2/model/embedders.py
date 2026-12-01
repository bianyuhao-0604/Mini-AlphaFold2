"""Input/recycling embedders (design §3): relpos pair init, aatype single init, prev 3-input embedder."""
import torch
from torch import nn


def relpos_onehot(residue_index, bins=32):
    """clip(j - i, -32, 32) + 32 -> (...,L,L,65) one-hot (parity-gated vs openfold relpos features)."""
    d = residue_index.unsqueeze(-2) - residue_index.unsqueeze(-1)
    d = d.clamp(-bins, bins) + bins
    return torch.nn.functional.one_hot(d, 2 * bins + 1).float()


class InputEmbedder(nn.Module):
    def __init__(self, c_s, c_z, c_m):
        super().__init__()
        self.single = nn.Linear(21, c_s, bias=False)
        self.pair = nn.Linear(65, c_z, bias=False)
        self.msa_cluster = nn.Linear(46, c_m, bias=False)
        self.msa_extra = nn.Linear(24, c_m, bias=False)

    def forward(self, batch):
        # aatype arrives already padded to L (see features.feature_pipeline.build_batch/collate).
        single = self.single(torch.nn.functional.one_hot(batch["aatype"].long(), 21).float())
        pair = self.pair(relpos_onehot(batch["residue_index"]).to(single.dtype))
        return single, pair


class RecyclingEmbedder(nn.Module):
    """prev inputs (design §12.3): pseudo-beta (pair dist + single xyz), prev distogram, prev pLDDT."""

    def __init__(self, c_s, c_z, dist_bins=64):
        super().__init__()
        self.pair = nn.Linear(dist_bins + 66, c_z)   # prev distogram(64) + prev pb pair dist(1) + relpos(65)
        self.single = nn.Linear(25, c_s)       # aatype 21 + pseudo-beta xyz(3) + prev plddt(1)
        self.norm_pair = nn.LayerNorm(c_z)
        self.norm_single = nn.LayerNorm(c_s)

    def forward(self, batch, single, pair, prev):
        pb = prev["pseudo_beta"]                                # (B,L,3)
        rel = relpos_onehot(batch["residue_index"]).to(pair.dtype)
        aat = torch.nn.functional.one_hot(batch["aatype"].long(), 21).to(pair.dtype)
        d = torch.cdist(pb.float(), pb.float()).unsqueeze(-1).to(pair.dtype)   # (B,L,L,1)
        pl = prev["plddt"].unsqueeze(-1) / 100.0                # (B,L,1)
        s_in = torch.cat([aat, pb.to(aat.dtype), pl.to(aat.dtype)], dim=-1)
        p_in = torch.cat([prev["distogram"].to(pair.dtype), d, rel.to(pair.dtype)], dim=-1)
        single = single + self.norm_single(self.single(s_in))
        pair = pair + self.norm_pair(self.pair(p_in))
        return single, pair


def initial_prev(batch, dist_bins, device):
    B, L = batch["aatype"].shape[:2]
    return {"pseudo_beta": torch.zeros(B, L, 3, device=device),
            "distogram": torch.zeros(B, L, L, dist_bins, device=device),
            "plddt": torch.zeros(B, L, device=device)}

"""Output heads (design §5): distogram / pLDDT / masked-MSA / exp_resolved (+ torsion head)."""
from torch import nn


class Heads(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.distogram = nn.Linear(cfg.c_z, cfg.distogram_bins)
        self.plddt = nn.Linear(cfg.c_s, cfg.plddt_bins)          # candidate A target = 100 x lDDT-Ca
        self.masked_msa = nn.Linear(cfg.c_m, cfg.msa_classes)
        self.exp_resolved = nn.Linear(cfg.c_s, cfg.exp_resolved_bins)
        self.torsion = nn.Linear(cfg.c_s, 7 * 2)                 # sin/cos, unnormalized (sidechain head; reconstruction gated on constants sync)

    def forward(self, single, pair, msa):
        B, L = single.shape[:2]
        return {
            "distogram": self.distogram(pair),                                    # (B,L,L,64)
            "plddt": self.plddt(single),                                          # (B,L,50)
            "masked_msa": self.masked_msa(msa),                                   # (B,S,L,22)
            "exp_resolved": self.exp_resolved(single),                            # (B,L,2)
            "torsion": self.torsion(single).view(B, L, 7, 2),                      # (B,L,7,2)
        }

"""YAML-backed config: the single source of truth (design doc §9 module interface constraints)."""
import dataclasses
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass
class ModelCfg:
    c_s: int; c_z: int; c_m: int
    extra_blocks: int; main_blocks: int
    msa_heads: int; tri_heads: int
    outer_hidden: int; transition_factor: int
    ipa_blocks: int; ipa_heads: int; qk_points: int; value_points: int; ipa_scalar_dim: int
    recycle_train: tuple; recycle_infer: int
    distogram_bins: int; distogram_min: float; distogram_max: float
    plddt_bins: int; msa_classes: int; exp_resolved_bins: int
    chunk_row: int; chunk_col: int; chunk_tri: int; chunk_outer: int
    grad_ckpt: bool
    pair_bias: bool = True


def load_model_cfg(path=None) -> ModelCfg:
    path = Path(path or ROOT / "configs" / "model_mini.yaml")
    m = yaml.safe_load(path.read_text())["model"]
    return ModelCfg(
        c_s=m["c_s"], c_z=m["c_z"], c_m=m["c_m"],
        extra_blocks=m["extra_evoformer_blocks"], main_blocks=m["main_evoformer_blocks"],
        msa_heads=m["msa_heads"], tri_heads=m["tri_heads"],
        outer_hidden=m["outer_product_hidden"], transition_factor=m["transition_factor"],
        ipa_blocks=m["ipa"]["blocks"], ipa_heads=m["ipa"]["heads"],
        qk_points=m["ipa"]["qk_points"], value_points=m["ipa"]["value_points"],
        ipa_scalar_dim=m["ipa"]["scalar_head_dim"],
        recycle_train=tuple(m["recycling"]["train_range"]), recycle_infer=m["recycling"]["infer_iters"],
        distogram_bins=m["heads"]["distogram_bins"], distogram_min=m["heads"]["distogram_min"],
        distogram_max=m["heads"]["distogram_max"], plddt_bins=m["heads"]["plddt_bins"],
        msa_classes=m["heads"]["masked_msa_classes"], exp_resolved_bins=m["heads"]["exp_resolved_bins"],
        chunk_row=m["attn_chunk_sizes"]["row_ms"], chunk_col=m["attn_chunk_sizes"]["col_ms"],
        chunk_tri=m["attn_chunk_sizes"]["tri_attn"], chunk_outer=m["attn_chunk_sizes"]["outer_rows"],
        grad_ckpt=m["use_gradient_checkpointing"], pair_bias=m["ipa"]["pair_bias"])


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def estimate_params(cfg: ModelCfg) -> int:
    """Analytic parameter count mirroring module construction (pure python; used by tests)."""
    L = lambda i, o: i * o + o  # Linear + bias
    ln = lambda c: 2 * c
    cs, cz, cm, h_ms, h_tri = cfg.c_s, cfg.c_z, cfg.c_m, cfg.msa_heads, cfg.tri_heads
    d_ms, d_tri = cm // h_ms, cz // h_tri
    def attn_qkvo(c_in, c_out, dim, heads, bias=1):
        n = heads * dim
        return L(c_in, n) * 2 + L(c_in, n) + L(c_in, n) + L(c_out, c_out) + L(c_in, c_out) * bias
    per_main = 0.0
    per_main += attn_qkvo(cm, cm, d_ms, h_ms, bias=1)                 # row attn (+pair bias proj)
    per_main += attn_qkvo(cm, cm, d_ms, h_ms, bias=0)                 # col attn
    per_main += 2 * (4 * L(cz, cz) + L(cz, cz))                       # triangle mult x2 (left/right/gates + out)
    per_main += 2 * attn_qkvo(cz, cz, d_tri, h_tri, bias=0) + 2 * L(cz, h_tri)  # triangle attn x2 (+bias proj)
    per_main += 2 * L(cm, cfg.outer_hidden) + L(cfg.outer_hidden ** 2, cz)      # outer product
    per_main += L(cm, cm * cfg.transition_factor) + L(cm * cfg.transition_factor, cm)  # msa transition
    per_main += L(cz, cz * cfg.transition_factor) + L(cz * cfg.transition_factor, cz)  # pair transition
    per_main += 6 * ln(cm) + 6 * ln(cz)
    total = per_main * cfg.main_blocks
    extra_block = (4 * L(cz, cz) + L(cz, cz)) * 2 + 2 * attn_qkvo(cz, cz, d_tri, h_tri, bias=0) \
        + 2 * L(cz, h_tri) + L(cz, cz) + L(cz, cz) + 4 * ln(cz)
    total += extra_block * cfg.extra_blocks
    hp, qkp, vpp, sd = cfg.ipa_heads, cfg.qk_points, cfg.value_points, cfg.ipa_scalar_dim
    per_ipa = (3 * L(cs, hp * sd)                                   # q/k/v scalar
               + L(cs, hp * qkp * 3) * 2 + L(cs, hp * vpp * 3)      # q/k/v points
               + L(cs, hp * vpp)                                     # v gate
               + L(hp * vpp * 3, cs) + L(hp * sd, cs)               # point/scalar out
               + L(cs, hp * 4) + L(cs, hp * 3)                       # per-head rigid update (quat4+trans3)
               + L(cs, hp)                                           # head combine weights
               + L(cs, cs) + L(cs, cs))                              # transitions
    per_ipa += ln(cs) * 3
    total += per_ipa * cfg.ipa_blocks
    total += L(21, cs) + L(65, cz)                                    # input embedders (aatype, relpos)
    total += L(cfg.distogram_bins + 66, cz) + L(25, cs)               # prev embedder (pair 64+1+65, single 21+3+1)
    total += L(cz, cfg.distogram_bins) + L(cs, cfg.plddt_bins) + L(cm, cfg.msa_classes) + L(cs, cfg.exp_resolved_bins)
    total += L(cs, cfg.plddt_bins)  # torsion-free plddt head reuse guard (structure scalar head)
    return round(total)


def estimate_activation_gb(cfg: ModelCfg, L=256, batch=8, ms=384, bf16=True):
    """Peak live-activation estimate with per-block checkpointing (design doc §11 M2 <44GB).

    Per-chunk logits: row (B,L,H,chunk_row,ms); col (B,S,H,chunk_col,chunk_col);
    tri (B,H,L,chunk_tri,L); outer chunk (B,chunk_outer,L,C,C); plus persistent
    msa/pair activations for checkpointed blocks.
    """
    b = 2 if bf16 else 4
    row_peak = batch * L * cfg.msa_heads * cfg.chunk_row * L * b
    col_peak = batch * cfg.msa_heads * cfg.chunk_col * cfg.chunk_col * b * (ms / ms)
    col_peak = batch * cfg.chunk_col * cfg.chunk_col * cfg.msa_heads * b * max(1, ms // ms) + 0
    col_peak = batch * L * cfg.msa_heads * cfg.chunk_col * cfg.chunk_col * b
    tri_peak = batch * cfg.tri_heads * L * cfg.chunk_tri * L * b
    outer_peak = batch * cfg.chunk_outer * L * cfg.outer_hidden ** 2 * b
    persistent = batch * (ms * L * cfg.c_m + L * L * cfg.c_z) * b * (cfg.main_blocks + 2)
    distogram_head = batch * L * L * cfg.distogram_bins * b
    ipa_cross = batch * L * L * cfg.ipa_heads * cfg.qk_points * 3 * b * 2
    total = row_peak + col_peak + tri_peak + outer_peak + persistent + distogram_head + ipa_cross
    return total / 1024 ** 3


def sentinel_throughput(workers, t_p95):
    return workers / t_p95

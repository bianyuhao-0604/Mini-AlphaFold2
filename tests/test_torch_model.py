import pytest

torch = pytest.importorskip("torch")
from mini_af2.config import estimate_params, load_model_cfg  # noqa: E402
from mini_af2.model.evoformer import TriangleAttention  # noqa: E402
from mini_af2.model.mini_af2 import MiniAF2  # noqa: E402


def tiny_cfg():
    cfg = load_model_cfg()
    cfg.c_s = 8; cfg.c_z = 8; cfg.c_m = 8
    cfg.main_blocks = 1; cfg.extra_blocks = 1
    cfg.msa_heads = 2; cfg.tri_heads = 2
    cfg.outer_hidden = 8; cfg.ipa_blocks = 1; cfg.ipa_heads = 2
    cfg.ipa_scalar_dim = 4
    return cfg


@pytest.mark.parametrize("stopping", [False, True])
def test_triangle_attention_chunks_match_full_attention(stopping):
    attention = TriangleAttention(c_z=8, heads=2, stopping=stopping, chunk=0)
    z = torch.randn(2, 9, 9, 8)
    mask = torch.ones(2, 9, 9)
    mask[:, -1, :] = 0
    mask[:, :, -1] = 0
    expected = attention(z, mask)
    attention.chunk = 4
    torch.testing.assert_close(attention(z, mask), expected)


def tiny_batch(B=2, L=10, S=6, S2=5):
    g = torch.Generator().manual_seed(0)
    return {
        "cluster_feat": torch.randn(B, 1, S, L, 46, generator=g),
        "extra_feat": torch.randn(B, 1, S2, L, 24, generator=g),
        "cluster_mask": torch.ones(B, 1, S, L),
        "res_mask": torch.cat([torch.ones(B, L - 2), torch.zeros(B, 2)], dim=1),
        "aatype": torch.zeros(B, L, dtype=torch.long),
        "coords_bb": torch.randn(B, L, 4, 3, generator=g),
        "bb_mask": torch.ones(B, L, 4),
        "residue_index": torch.arange(L).unsqueeze(0).expand(B, L),
        "is_truth": torch.tensor([True, False]),
        "teacher_plddt": torch.full((B, L), 80.0),
        "n_res": torch.tensor([L - 2, L - 2]),
        "crop_len": L,
        "msa_classes": torch.randint(0, 22, (B, 1, S, L)),
        "resolved": torch.ones(B, L),
        "sample_id": ["a", "b"],
    }


def test_forward_shapes_and_finite():
    model = MiniAF2(tiny_cfg())
    out = model(tiny_batch(), recycle_iters=1)
    assert out["distogram"].shape[-1] == 64
    assert out["plddt"].shape[-1] == 50
    assert out["masked_msa"].shape[-1] == 22
    assert torch.isfinite(out["distogram"]).all()


def test_backward_finite():
    cfg = tiny_cfg()
    model = MiniAF2(cfg)
    batch = tiny_batch()
    out = model(batch, recycle_iters=1)
    loss = out["distogram"].float().pow(2).mean() + out["plddt"].float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_full_config_param_count_matches_estimator_band():
    cfg = load_model_cfg()
    model = MiniAF2(cfg)
    n = sum(p.numel() for p in model.parameters())
    assert 1.5e6 <= n <= 4.5e6, f"full model params {n}"
    est = estimate_params(cfg)
    assert abs(n - est) / n < 0.35, f"estimator drift: real {n} vs est {est}"
    print(f"real params {n/1e6:.2f}M | estimator {est/1e6:.2f}M")


def test_conf_target_stop_gradient():
    cfg = tiny_cfg()
    model = MiniAF2(cfg)
    batch = tiny_batch()
    out = model(batch, recycle_iters=1)
    # candidate A target must be detached: computing it should not hold grad_fn
    ca_pred = out["rigid_final"][1][0]
    ref_ca = batch["coords_bb"][0, :, 1]
    from mini_af2.eval.lddt import lddt_ca_per_residue
    lddt, _ = lddt_ca_per_residue(ca_pred, ref_ca, batch["res_mask"][0])
    assert not lddt.requires_grad

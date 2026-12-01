import pytest

torch = pytest.importorskip("torch")
from mini_af2.loss.distogram import true_distogram_bins  # noqa: E402
from mini_af2.loss.fape import fape  # noqa: E402
from mini_af2.loss.violation import violation_weight  # noqa: E402
from mini_af2.model.rigids import inverse_transform, rigid_from_3_points, transform  # noqa: E402


def test_fape_self_alignment_zero():
    N = torch.tensor([[[0.0, 0.0, -1.0], [1.0, 0.0, -1.0]]])
    CA = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    Cb = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]])
    R, t = rigid_from_3_points(N, CA, Cb)
    bb = torch.stack([N.squeeze(1), CA.squeeze(1), Cb.squeeze(1),
                      torch.zeros_like(CA.squeeze(1))], dim=2)          # (B,L,4,3)
    pair_valid = torch.ones(1, 2, 2)
    mask = torch.ones(1, 2)
    err = fape((R, t), (R, t), bb, bb, mask, pair_valid, clamp=10.0)
    assert float(err) < 1e-4


def test_rigid_roundtrip():
    N = torch.tensor([[[0.0, 0.0, -1.0]]]); CA = torch.tensor([[[1.0, 2.0, 3.0]]]); Cb = torch.tensor([[[2.0, 2.0, 3.0]]])
    R, t = rigid_from_3_points(N, CA, Cb)
    x = torch.tensor([[[4.0, 5.0, 6.0]]])
    local = inverse_transform(R, t, x)
    back = transform(R, t, local)
    assert torch.allclose(back, x, atol=1e-5)


def test_distogram_bins_clamped():
    b = true_distogram_bins(torch.tensor([[0.0, 40.0]]))
    assert b[0, 0] == 0 and b[0, 1] == 63


def test_violation_ramp():
    assert violation_weight(0, 100, 0.6) == 0.0
    assert violation_weight(60, 100, 0.6) == 0.0
    assert 0 < violation_weight(80, 100, 0.6) < 1.0
    assert violation_weight(100, 100, 0.6) == 1.0

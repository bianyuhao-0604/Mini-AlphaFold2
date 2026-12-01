"""OpenFold comparisons for the constants and numerical operations shared by both projects."""
import random

import pytest

from mini_af2 import constants as C

pytestmark = pytest.mark.slow


def test_atom37_and_chi_match_openfold():
    reference = pytest.importorskip("openfold.np.residue_constants")
    assert list(C.ATOM37) == list(reference.atom_types)
    for residue, name in reference.restype_1to3.items():
        assert [atoms for atoms in C.CHI_ATOMS[residue] if atoms] == [
            tuple(atoms) for atoms in reference.chi_angles_atoms[name]
        ]
    assert not any(C.CHI_ATOMS["X"])


def test_msa_residue_features_match_openfold_after_channel_remap():
    reference = pytest.importorskip("openfold.np.residue_constants")
    torch = pytest.importorskip("torch")
    from mini_af2.features.feature_pipeline import one_hot, seqs_to_tensor

    ordering = {**reference.restype_order_with_x, "-": len(reference.restype_order_with_x)}
    mini_columns = [ordering[residue] for residue in C.MSA_ALPHABET]
    rng = random.Random(7)
    sequences = ["".join(rng.choices(C.MSA_ALPHABET, k=31)) for _ in range(32)]
    encoded = one_hot(seqs_to_tensor(sequences, C.MSA_CLS), len(C.MSA_ALPHABET))
    expected = torch.stack([
        torch.as_tensor(reference.sequence_to_onehot(sequence, ordering)[:, mini_columns])
        for sequence in sequences
    ]).float()
    torch.testing.assert_close(encoded, expected, atol=1e-3, rtol=0)


def test_backbone_frames_and_rigid_transforms_match_openfold():
    reference = pytest.importorskip("openfold.utils.rigid_utils")
    torch = pytest.importorskip("torch")
    from mini_af2.model.rigids import inverse_transform, rigid_from_3_points, transform

    rng = torch.Generator().manual_seed(12)
    n, ca, c, points = (torch.randn(32, 3, generator=rng) for _ in range(4))
    rotation, translation = rigid_from_3_points(n, ca, c)
    expected = reference.Rigid.from_3_points(2 * ca - c, ca, n)
    torch.testing.assert_close(rotation, expected.get_rots().get_rot_mats(), atol=1e-4, rtol=0)
    torch.testing.assert_close(translation, expected.get_trans(), atol=1e-4, rtol=0)
    torch.testing.assert_close(transform(rotation, translation, points), expected.apply(points), atol=1e-4, rtol=0)
    torch.testing.assert_close(inverse_transform(rotation, translation, points),
                               expected.invert_apply(points), atol=1e-4, rtol=0)


def test_fape_with_asymmetric_pair_mask_matches_openfold_rigid_reference():
    reference = pytest.importorskip("openfold.utils.rigid_utils")
    torch = pytest.importorskip("torch")
    from mini_af2.loss.fape import fape

    rng = torch.Generator().manual_seed(13)
    points = torch.randn(3, 4, 3, generator=rng)
    target = torch.randn(3, 4, 3, generator=rng)
    pred = reference.Rigid.from_3_points(points[:, 0], points[:, 1], points[:, 2])
    true = reference.Rigid.from_3_points(target[:, 0], target[:, 1], target[:, 2])
    pair_mask = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    atom_mask = torch.tensor([[1., 0., 0., 1.], [1., 1., 1., 0.], [0., 1., 0., 0.]])
    delta = pred[:, None, None].invert_apply(points[None]) - true[:, None, None].invert_apply(target[None])
    valid = pair_mask[..., None] * atom_mask
    expected = ((delta.norm(dim=-1).clamp(max=2.0) * valid).sum() / valid.sum())
    actual = fape(
        (pred.get_rots().get_rot_mats()[None], pred.get_trans()[None]),
        (true.get_rots().get_rot_mats()[None], true.get_trans()[None]),
        points[None], target[None], atom_mask[None], pair_mask[None], clamp=2.0,
    )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)

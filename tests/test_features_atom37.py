"""Parity gate for the dependency-free structure helpers in ``features/atom37.py``.

``features/atom37.py`` is a pure-python (no numpy/torch) twin of ``model/rigids.py``,
kept so data-prep code can place frames without pulling in torch. This test is its
only caller-gate: every geometric primitive must agree with the torch implementation
to float64 round-off, including the storage convention (python returns *rows*
[e1,e2,e3], torch returns *columns*, i.e. one is the transpose of the other).
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mini_af2.features import atom37  # noqa: E402
from mini_af2.model.rigids import inverse_transform, rigid_from_3_points  # noqa: E402

ATOL = 1e-12


def _random_backbone(n, seed=0):
    rng = np.random.default_rng(seed)
    pts = [rng.normal(size=(n, 3)) for _ in range(3)]
    return [torch.tensor(p, dtype=torch.float64) for p in pts]


def test_frame_convention_matches_torch():
    n, ca, c = _random_backbone(32)
    R_t, t_t = rigid_from_3_points(n, ca, c)
    for i in range(len(n)):
        R_py, t_py = atom37.rigid_from_3_points(
            tuple(n[i].tolist()), tuple(ca[i].tolist()), tuple(c[i].tolist()))
        assert np.allclose(np.asarray(R_py), R_t[i].T.numpy(), atol=ATOL)
        assert np.allclose(np.asarray(t_py), t_t[i].numpy(), atol=ATOL)
        # orthonormal, right-handed
        R = np.asarray(R_py)
        assert np.allclose(R @ R.T, np.eye(3), atol=ATOL)
        assert np.isclose(np.linalg.det(R), 1.0, atol=ATOL)


def test_apply_inverse_matches_torch():
    n, ca, c = _random_backbone(8, seed=1)
    R_t, t_t = rigid_from_3_points(n, ca, c)
    rng = np.random.default_rng(2)
    for i in range(len(n)):
        R_py, t_py = atom37.rigid_from_3_points(
            tuple(n[i].tolist()), tuple(ca[i].tolist()), tuple(c[i].tolist()))
        x = tuple(rng.normal(size=3))
        got = np.asarray(atom37.apply_inverse(R_py, t_py, x))
        want = inverse_transform(R_t[i], t_t[i], torch.tensor(x, dtype=torch.float64)).numpy()
        assert np.allclose(got, want, atol=ATOL)


def test_pseudo_beta_and_nmr_helpers():
    assert [atom37.pseudo_beta_name(True), atom37.pseudo_beta_name(False)] == ["CB", "CA"]
    assert atom37.is_nmraudate("SOLUTION NMR") is True
    assert atom37.is_nmraudate(None) is False

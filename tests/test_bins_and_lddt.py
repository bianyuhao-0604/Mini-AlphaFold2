from mini_af2 import constants as C
from mini_af2.eval.lddt import lddt_pure_python


def test_distogram_edges():
    assert C.distogram_bin(2.3125) == 0
    assert C.distogram_bin(21.6875) == 63
    assert C.distogram_bin(12.0) == 32


def test_lddt_identical_is_one():
    true = [(0, 0, 0), (5, 0, 0), (0, 5, 0)]
    out = lddt_pure_python(true, true, [1, 1, 1])
    assert all(abs(x - 1.0) < 1e-9 for x in out)


def test_lddt_bad_prediction_low():
    true = [(0, 0, 0), (5, 0, 0), (0, 5, 0)]
    pred = [(0, 0, 0), (10, 0, 0), (0, 10, 0)]
    out = lddt_pure_python(pred, true, [1, 1, 1])
    assert all(0.0 <= x < 1.0 for x in out)


def test_lddt_scale_matches_confidence_design():
    assert C.plddt_bin(100.0 * 0.99) == C.plddt_bin(99.0) == 49
    assert C.plddt_bin(100.0 * 0.5) == 25

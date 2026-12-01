from mini_af2 import constants as C


def test_atom37_table():
    assert len(C.ATOM37) == 37
    assert len(set(C.ATOM37)) == 37
    for name in ("N", "CA", "C", "O"):
        assert C.ATOM37.index(name) == C.BACKBONE_IDX[name]


def test_alphabets():
    assert len(C.RESTYPES) == 21 and len(C.MSA_ALPHABET) == 22
    assert set(C.MSA_ALPHABET[:20]) == set(C.AA20)


def test_bins_monotonic_and_clamped():
    bins = [C.distogram_bin(d) for d in (2.0, 2.3125, 5.0, 12.0, 21.6875, 30.0)]
    assert bins[0] == 0 and bins[1] == 0 and bins[2] < bins[3] and bins[-1] == 63
    assert C.plddt_bin(0) == 0 and C.plddt_bin(100) == 49
    assert all(b2 >= b1 for b1, b2 in zip(bins, bins[1:]))


def test_chi_table_covers_all():
    assert set(C.CHI_ATOMS) == set(C.RESTYPES)
    assert C.N_CHI["G"] == 0 and C.N_CHI["K"] == 4 and C.N_CHI["S"] == 1

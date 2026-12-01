from mini_af2.train.seed import derive_seed


def test_deterministic_and_recycle_separated():
    a = derive_seed(0, "s1", 0)
    assert a == derive_seed(0, "s1", 0)
    assert a != derive_seed(0, "s1", 1)
    assert a != derive_seed(1, "s1", 0)
    assert 0 <= a < 2 ** 32

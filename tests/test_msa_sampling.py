import random

from mini_af2.features import msa_sampling as M

QUERY = "A" * 40
SIM75 = "A" * 30 + "C" * 10          # 75% agreement with query
SIM25 = "A" * 10 + "C" * 30          # 25%
GAPPED = "A-" * 20                   # 50% agreement


def test_agreement_threshold_semantics():
    seqs = [QUERY, SIM75, SIM25, GAPPED]
    assigned, rest = M.assign_to_clusters(seqs, [0], (0, 40), threshold=0.62)
    assert assigned.get(0) == [1]
    assert rest == [2, 3]


def test_query_always_center():
    assert M.sample_cluster_centers(10, 3, random.Random(7))[0] == 0


def test_variant_reproducible_and_seed_separated():
    seqs = [QUERY] + [("A" * 30 + "C" * 10) for _ in range(8)] + [SIM25] * 4
    v1 = M.sample_msa_variant(seqs, (0, 40), 4, 4, seed=123)
    v2 = M.sample_msa_variant(seqs, (0, 40), 4, 4, seed=123)
    v3 = M.sample_msa_variant(seqs, (0, 40), 4, 4, seed=124)
    assert v1["centers"] == v2["centers"]
    assert (v1["centers"], v1["extra"]) != (v3["centers"], v3["extra"])


def test_extra_no_overlap_with_clusters():
    seqs = [QUERY] + [SIM75] * 5 + [SIM25] * 5
    v = M.sample_msa_variant(seqs, (0, 40), 2, 3, seed=5)
    members_rows = {r for rows in v["members"].values() for r in rows}
    assert not (set(v["extra"]) & members_rows)


def test_pad_plan():
    assert M.pad_plan(100, 128) == 28 and M.pad_plan(128, 128) == 0

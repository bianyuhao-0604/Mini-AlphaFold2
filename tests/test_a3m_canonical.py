from mini_af2.features import a3m

TEXT = """>query
MKTAYIAK
>s1
mkTAyIAKde
>s2
MKTEYIAK
>dup
MKTAYIAK
"""


def test_parse_count():
    recs = a3m.parse_a3m(TEXT)
    assert len(recs) == 4


def test_strip_inserts():
    assert a3m.strip_inserts(recs0()) == "MKTAYIAK"
    assert a3m.strip_inserts("mkTAyIAKde") == "TAIAK"


def recs0():
    return a3m.parse_a3m(TEXT)[0][1]


def test_deletion_lengths():
    assert a3m.deletion_lengths("mkTAyIAKde") == [2, 0, 1, 0, 0]


def test_dedup_preserves_order():
    recs = a3m.dedup(a3m.parse_a3m(TEXT))
    assert len(recs) == 3 and recs[0][1] == "MKTAYIAK"


def test_concat_order():
    msas = {"bfd": [(">b1", "AAAA")], "uniref90": [(">u0", "MKT")], "mgnify": [(">m1", "CCCC")]}
    merged = a3m.concat(msas)
    assert merged[0][1] == "MKT" and merged[1][1] == "CCCC" and merged[2][1] == "AAAA"


def test_canonical():
    assert a3m.canonical("mkTA-yiAKde") == "TAAK"
    assert a3m.canonical("MKTAYIAK") == "MKTAYIAK"

"""A3M parsing/merging — pure python (no numpy/torch) so M1 parity tests run anywhere."""
from .. import constants as C


def parse_a3m(text):
    """Return [(header, gapped_seq)] in file order. Lowercase = insertion (kept for deletion stats)."""
    out, hdr, seq = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                out.append((hdr, "".join(seq)))
            hdr, seq = line[1:], []
        else:
            seq.append(line)
    if hdr is not None:
        out.append((hdr, "".join(seq)))
    return out


def strip_inserts(seq):
    return "".join(ch for ch in seq if not ch.islower())


def deletion_lengths(seq):
    """Per-position insertion run lengths from a3m lowercase annotations."""
    out, run = [], 0
    for ch in seq:
        if ch.islower():
            run += 1
        else:
            out.append(run)
            run = 0
    return out


def dedup(records):
    seen, out = set(), []
    for hdr, seq in records:
        key = strip_inserts(seq)
        if key not in seen:
            seen.add(key)
            out.append((hdr, seq))
    return out


def concat(msas, order=("uniref90", "mgnify", "bfd")):
    """Merge MSAs in AF2 order (design §4.3); first record of the first MSA is the query."""
    merged = []
    for name in order:
        merged.extend(msas.get(name, []))
    return dedup(merged)


def canonical(seq):
    """Audit canonical form: uppercase, no gaps, no a3m inserts (design §4.4, review-5 #10)."""
    return strip_inserts(seq).upper().replace("-", "").replace(".", "")


def seq_to_classes(seq):
    return [C.MSA_CLS.get(ch.upper(), C.MSA_CLS["X"]) if ch != "-" else C.MSA_CLS["-"] for ch in seq]


def cluster_profile(members_classes, n_cls=22):
    """Mean one-hot profile over cluster members (pure python)."""
    prof = [[0.0] * n_cls for _ in range(len(members_classes[0]))]
    n = len(members_classes)
    for seq in members_classes:
        for i, c in enumerate(seq):
            prof[i][c] += 1.0 / n
    return prof


def agreement(a, b):
    """Position-wise identity including gaps (AF2 nearest-neighbor agreement; threshold ~0.62 parity-gated)."""
    n = max(1, min(len(a), len(b)))
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / n

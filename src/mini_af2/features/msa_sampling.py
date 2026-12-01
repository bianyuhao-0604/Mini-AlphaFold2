"""MSA cluster sampling — AF2 semantics (sample_msa + nearest_neighbor_clusters, parity-gated).

Pure python core operating on gapped strings so tests run without numpy/torch;
torch feature pipeline wraps this.  Threshold 0.62 is the parity-gated AF2 config value.
"""
import random


def sample_cluster_centers(n_rows, n_clust, rng):
    """Sample n_clust row indices without replacement; the query (row 0) is always kept."""
    rows = list(range(1, n_rows))
    rng.shuffle(rows)
    centers = [0] + rows[: max(0, n_clust - 1)]
    return centers


def assign_to_clusters(seqs, centers, crop_slice, threshold=0.62):
    """Assign each non-center sequence to its nearest center if agreement >= threshold.

    Returns ``(assigned, rest)``: ``assigned`` maps ``center_idx -> [row ids]`` for rows that
    cleared the threshold; ``rest`` lists row ids that did not (candidates for the extra MSA
    draw). Center rows themselves are skipped, so ``assigned`` may contain empty lists.
    """
    assigned = {}
    rest = []
    cs = slice(*crop_slice)
    for r, seq in enumerate(seqs):
        if r in centers:
            continue
        best, best_agree = None, -1.0
        for ci, c in enumerate(centers):
            ag = _agreement(seq[cs], seqs[c][cs])
            if ag > best_agree:
                best, best_agree = ci, ag
        if best is not None and best_agree >= threshold:
            assigned.setdefault(best, []).append(r)
        else:
            rest.append(r)
    return assigned, rest


def _agreement(a, b):
    n = max(1, min(len(a), len(b)))
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / n


def sample_extra(rest, n_extra, rng):
    rest = list(rest)
    rng.shuffle(rest)
    return rest[:n_extra]


def sample_msa_variant(seqs, crop_slice, nclust, nextra, seed, threshold=0.62):
    """One per-recycle variant: centers + cluster members + extra rows (design §3/§4.3)."""
    rng = random.Random(seed)
    centers = sample_cluster_centers(len(seqs), nclust, rng)
    assigned, rest = assign_to_clusters(seqs, centers, crop_slice, threshold)
    extra = sample_extra(rest, min(nextra, len(rest)), rng)
    members = {c: [centers[c]] + assigned.get(c, []) for c in range(len(centers))}
    return {"centers": centers, "members": members, "extra": extra}


def pad_plan(n_selected, target):
    """Rows < target are padded by repeating the query row (parity-gated vs openfold pad_msa)."""
    return max(0, target - n_selected)

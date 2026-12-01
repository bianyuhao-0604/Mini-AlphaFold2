"""MSA leakage audit (design §4.4): exact-match overlap rate vs the global hash index.

Canonicalization (uppercase, strip gaps, strip a3m inserts) precedes hashing; blake2b-128
(no dependency) with an optional XXH3 fast path.  exact-match is a lower bound of homolog leakage.
"""
import hashlib
from pathlib import Path

from ..features.a3m import canonical


def seq_hash(canonical_seq):
    return hashlib.blake2b(canonical_seq.encode(), digest_size=16).digest()


def build_hash_index(a3m_paths, max_rows=50000, progress=None):
    """M1 artifact: {hash} set over canonical unique rows (design: ~1e9 rows -> 16GB + metadata)."""
    index = set()
    seen_per_file = 0
    for p in a3m_paths:
        text = Path(p).read_text()
        count = 0
        for line in text.splitlines():
            if line.startswith(">") or not line.strip():
                continue
            index.add(seq_hash(canonical(line)))
            count += 1
            if count >= max_rows:
                break
        seen_per_file += 1
        if progress:
            progress(seen_per_file)
    return index


def overlap_rate(query_a3m_path, index, max_rows=50000):
    hits, total = 0, 0
    for line in Path(query_a3m_path).read_text().splitlines():
        if line.startswith(">") or not line.strip():
            continue
        total += 1
        hits += seq_hash(canonical(line)) in index
        if total >= max_rows:
            break
    return hits / max(1, total)

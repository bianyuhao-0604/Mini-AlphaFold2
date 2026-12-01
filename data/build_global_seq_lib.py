"""M1: global canonical sequence library + provenance map + blake2b-128 hash index (design S4.4).

Outputs: (a) seqs.fasta for MMseqs2 DB building, (b) provenance.jsonl
{seq_hash: [cluster_id...]}, (c) hash_index.pkl (set of 16-byte digests).
Canonicalization: uppercase + strip gaps + strip a3m inserts (review-5 #10).
"""
import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mini_af2.eval.leakage_metrics import seq_hash
from mini_af2.features.a3m import canonical, parse_a3m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msa-glob", default="data_cache/ops/*.a3m.gz")
    ap.add_argument("--max-rows", type=int, default=50000)
    ap.add_argument("--out-dir", default="data_cache/seq_lib")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    provenance, index, fasta = {}, set(), []
    pat = Path(a.msa_glob)
    prov_paths = sorted((pat.parent if pat.is_absolute() else Path(".") / pat.parent).glob(pat.name))
    for p in prov_paths:
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", errors="ignore") as handle:
            rows = parse_a3m(handle.read())[: a.max_rows]
        cid = p.name.removesuffix(".gz").removesuffix(".a3m").removesuffix(".msa")
        for _, seq in rows:
            c = canonical(seq)
            if not c:
                continue
            h = seq_hash(c)
            provenance.setdefault(h.hex(), []).append(cid)
            if h not in index:
                index.add(h)
                fasta.append(f">{h.hex()}\n{c}")
        print(f"{p.name}: cumulative unique {len(index)}", flush=True)
    (out / "seqs.fasta").write_text("\n".join(fasta) + "\n")
    (out / "provenance.jsonl").write_text("\n".join(json.dumps({"h": k, "clusters": v}) for k, v in provenance.items()))
    (out / "hash_index.pkl").write_bytes(pickle.dumps(index))
    print(f"unique seqs {len(index)} | fasta {len(fasta)}")


if __name__ == "__main__":
    main()

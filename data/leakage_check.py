"""M1: leakage triangle (design S4.4) - CASP14 dual-path exclusion + 3-party linclust + audit.

``--dry-run`` prints the plan and returns **without touching the target list or the
sequence library**, so the wiring can be smoke-tested on a machine where those M1
artifacts do not exist yet.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import yaml


def _print_plan(fa, seq_db, cfg):
    print("linclust cmd (run at M1): mmseqs linclust seqs.fasta clu tmp --min-seq-id",
          cfg["leakage"]["linclust"]["min_seq_id"], "-c", cfg["leakage"]["linclust"]["coverage"])
    print(f"query fasta -> {fa}")
    print(f"sequence library -> {seq_db}")
    print("audit: overlap-rate per eval chain via hash_index.pkl (see eval/leakage_metrics.py)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", type=Path, help="input L1 training manifest")
    ap.add_argument("--out-manifest", type=Path, help="destination for filtered training rows")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())["data"]
    seq_db = Path(cfg["base_dir"]) / "seq_lib" / "seqs.fasta"
    fa = Path(cfg["base_dir"]) / "casp14_targets.fasta"
    if a.dry_run:
        print(f"dry-run: target list {cfg['casp14']['target_list']} (not read)")
        _print_plan(fa, seq_db, cfg)
        return 0
    base = Path(cfg["base_dir"])
    manifest = a.manifest or base / "l1/manifest.jsonl"
    filtered = a.out_manifest or base / "l1/manifest_filtered.jsonl"
    if manifest.resolve() == filtered.resolve():
        ap.error("the filtered manifest must have a separate path")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    targets_path = Path(cfg["casp14"]["target_list"])
    if not targets_path.is_file():
        raise SystemExit(f"[leakage] CASP14 target list not found: {targets_path}")
    targets = []
    for line in targets_path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2 or not re.fullmatch(r"[0-9][A-Za-z0-9]{3}", fields[0]) \
                or not re.fullmatch(r"[A-Za-z]+", fields[1]):
            ap.error("CASP14 target list must contain PDB_ID and protein sequence on each line")
        targets.append((fields[0].upper(), fields[1].upper()))
    if not targets:
        ap.error("CASP14 target list is empty")
    s = cfg["casp14"]["search"]
    # path 1: PDB pool by PDB id
    removed_pdb = {pid for pid, _ in targets}
    # path 2: distill pool by sequence search against the global library
    fa.parent.mkdir(parents=True, exist_ok=True)
    fa.write_text("".join(f">{i}\n{seq}\n" for i, (_, seq) in enumerate(targets)))
    provenance_path = seq_db.with_name("provenance.jsonl")
    provenance = [json.loads(line) for line in provenance_path.read_text().splitlines() if line.strip()]
    hits = base / "casp14_hits.tsv"
    subprocess.run(["mmseqs", "easy-search", str(fa), str(seq_db), str(hits),
                    str(base / "mmseqs_tmp"), "--min-seq-id", str(s["min_seq_id"]),
                    "-c", str(s["coverage"]), "--cov-mode", "2", "--format-output", "target"], check=True)
    hit_hashes = {line.strip() for line in hits.read_text().splitlines() if line.strip()}
    hit_hashes.update(hashlib.blake2b(seq.encode(), digest_size=16).hexdigest() for _, seq in targets)
    removed_clusters = {c for entry in provenance if entry["h"] in hit_hashes for c in entry["clusters"]}

    kept = []
    for row in rows:
        sample_id = row["sample_id"]
        pdb_id = row.get("pdb_id") or sample_id.split("_", 1)[0].split(".", 1)[0]
        cluster_id = row.get("cluster_id") or sample_id
        if row.get("is_truth") and pdb_id.upper() in removed_pdb:
            continue
        if not row.get("is_truth") and cluster_id in removed_clusters:
            continue
        kept.append(row)
    filtered.parent.mkdir(parents=True, exist_ok=True)
    filtered.write_text("".join(json.dumps(row) + "\n" for row in kept))
    print(f"kept {len(kept)}/{len(rows)} training rows -> {filtered}")
    _print_plan(fa, seq_db, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

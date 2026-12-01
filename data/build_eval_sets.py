"""Create disjoint training, validation and external holdout manifests."""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1-manifest", type=Path)
    ap.add_argument("--depth-file", default="data_cache/msa_depths.json")
    ap.add_argument("--domain-file", default="data_cache/n_domains.json")
    ap.add_argument("--out-dir", default="data_cache/eval")
    ap.add_argument("--train-manifest", type=Path, help="default: manifest_train.jsonl beside the input")
    ap.add_argument("--val-limit", type=int, default=256)
    ap.add_argument("--external-limit", type=int, default=3000)
    a = ap.parse_args()
    if a.val_limit < 0 or a.external_limit < 0:
        ap.error("holdout limits must be nonnegative")
    source = a.l1_manifest
    if source is None:
        source = Path("data_cache/l1/manifest_filtered.jsonl")
        if not source.is_file():
            source = source.with_name("manifest.jsonl")
    out = Path(a.out_dir)
    train_out = a.train_manifest or source.with_name("manifest_train.jsonl")
    val_out, external_out = out / "val_manifest.jsonl", out / "external_manifest.jsonl"
    if len({path.resolve() for path in (source, train_out, val_out, external_out)}) != 4:
        ap.error("input and output manifests must have distinct paths")
    with source.open() as manifest:
        rows = [json.loads(line) for line in manifest if line.strip()]
    if len({row["sample_id"] for row in rows}) != len(rows):
        ap.error("input sample IDs must be unique")
    depth_file = Path(a.depth_file)
    domain_file = Path(a.domain_file)
    depth = json.loads(depth_file.read_text()) if depth_file.exists() else {}
    domains = json.loads(domain_file.read_text()) if domain_file.exists() else {}
    buckets = {"deep_single": [], "deep_multi": [], "shallow_single": [], "shallow_multi": []}
    for r in rows:
        d = depth.get(r["sample_id"], 0)
        nd = domains.get(r["sample_id"], 1)
        key = ("deep" if d > 200 else "shallow") + ("_single" if nd == 1 else "_multi")
        buckets[key].append({**r, "msa_depth": d, "n_domains": nd})
    quota = {"deep_single": 100, "deep_multi": 60, "shallow_single": 56, "shallow_multi": 40}
    rng = random.Random(0)
    val = []
    for k, rows_k in buckets.items():
        rng.shuffle(rows_k)
        val.extend(rows_k[:min(quota[k], a.val_limit - len(val))])
    val_ids = {r["sample_id"] for r in val}
    external = [r for bucket in buckets.values() for r in bucket
                if r["sample_id"] not in val_ids][:a.external_limit]
    held_out = val_ids | {r["sample_id"] for r in external}
    train = [r for r in rows if r["sample_id"] not in held_out]
    for path, records in ((train_out, train), (val_out, val), (external_out, external)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in records)
    print(f"train {len(train)} | val {len(val)} | external {len(external)}")


if __name__ == "__main__":
    main()

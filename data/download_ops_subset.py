"""M1: download the OPS subset (10w clusters target) with resume + sha256, --dry-run supported.

Endpoints/manifests come from configs/data.yaml (placeholders until M1 fills them — design §4.1).
``--manifest`` is only required for a real (non dry-run) download: a dry run just reports the
configured target so the plumbing can be smoke-tested before the manifest exists.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import yaml


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, expected_sha256=None):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        if expected_sha256 and sha256_file(tmp) != expected_sha256:
            raise SystemExit(f"sha256 mismatch for {dest}")
        if not tmp.stat().st_size:
            raise SystemExit(f"empty download for {dest}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", default=None,
                    help="jsonl: {cluster_id, msa_url, struct_url, sha256} (required unless dry-run)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.manifest:
        ap.error("--manifest is required unless --dry-run")
    cfg = yaml.safe_load(Path(a.config).read_text())["data"]
    if a.manifest:
        with open(a.manifest) as manifest:
            rows = [json.loads(line) for line in manifest if line.strip()]
    else:
        rows = []
    print(f"manifest rows: {len(rows)} | distill target: {cfg['ops']['distill_clusters_target']}")
    if a.dry_run:
        return 0
    base = Path(cfg["base_dir"]) / "ops"
    for r in rows:
        dest = base / f"{r['cluster_id']}.msa.a3m.gz"
        want = r.get("sha256")
        if not dest.is_file() or not dest.stat().st_size or (want and sha256_file(dest) != want):
            fetch(r["msa_url"], dest, expected_sha256=want)
        struct = base / f"{r['cluster_id']}.pred.pdb"
        if r.get("struct_url") and (not struct.is_file() or not struct.stat().st_size):
            fetch(r["struct_url"], struct)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

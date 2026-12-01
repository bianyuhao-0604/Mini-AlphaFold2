"""M1: batch-fetch mmCIF for the training pool from the RCSB mirror (resume + sha256-free).

A single 404 / DNS blip must not abort a 100k-id batch: failures are collected,
printed, written to ``<base_dir>/pdb/fetch_failed.txt`` and retried on the next run
(already-downloaded ids are skipped). Pass ``--strict`` to exit non-zero instead.
"""
import argparse
import urllib.error
import urllib.request
from pathlib import Path

import yaml

TIMEOUT_S = 60


def fetch(pdb_id, mirror, dest):
    """Download one entry. Returns "cached" | "ok". Raises on network/HTTP errors."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    url = f"{mirror.rstrip('/')}/{pdb_id.upper()}.cif"
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:
        payload = r.read()
    if not payload:
        raise ValueError(f"empty body from {url}")
    dest.write_bytes(payload)
    return "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--ids", required=True, help="file of PDB ids (one per line)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any id failed (default: report and exit 0)")
    a = ap.parse_args(argv)
    data_cfg = yaml.safe_load(Path(a.config).read_text())["data"]
    cfg = data_cfg["pdb"]
    ids = [line.strip() for line in Path(a.ids).read_text().splitlines() if line.strip()]
    print(f"{len(ids)} entries | cutoff {cfg['train_date_cutoff']}")
    if a.dry_run:
        return 0
    dest_dir = Path(data_cfg["base_dir"]) / "pdb"
    tally = {"ok": 0, "cached": 0}
    failed = []
    for pid in ids:
        try:
            tally[fetch(pid, cfg["mirror"], dest_dir / f"{pid.upper()}.cif")] += 1
        except (urllib.error.URLError, ValueError, OSError) as exc:
            failed.append(pid)
            print(f"[FAIL] {pid}: {exc}")
    print(f"ok={tally['ok']} cached={tally['cached']} failed={len(failed)}")
    if failed:
        fail_path = dest_dir / "fetch_failed.txt"
        fail_path.parent.mkdir(parents=True, exist_ok=True)
        with fail_path.open("w", encoding="utf-8") as fh:
            fh.write("\n".join(failed) + "\n")
        print(f"failed ids -> {fail_path}")
        return 1 if a.strict else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

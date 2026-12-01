"""M1: mmCIF -> L1 npz (backbone coords fp16, masks, aatype) with AF2-style filters (design §4.1).

Filters (parity-gated vs SI §1.2): X-ray/cryo-EM only (NMR excluded), resolution < 9A,
single-AA fraction <= 30%, chain length 16-1024.
"""
import argparse
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from mini_af2 import constants as C

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_mmcif_atoms(path):
    """Read backbone atoms from the first model and extract release metadata."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        cif = MMCIF2Dict(f)
    revisions = (cif.get("_pdbx_audit_revision_history.revision_date")
                 or cif.get("_database_PDB_rev.date", []))
    release_dates = [date.fromisoformat(value) for value in revisions if value not in (".", "?")]
    resolutions = cif.get("_refine.ls_d_res_high", []) + cif.get("_em_3d_reconstruction.resolution", [])
    meta = {
        "method": " ".join(cif.get("_exptl.method", [])),
        "resolution": next((value for value in resolutions if value not in (".", "?")), "99"),
        "release_date": min(release_dates, default=None),
    }
    chains = {}
    fields = ("auth_asym_id", "label_atom_id", "label_seq_id", "label_comp_id",
              "Cartn_x", "Cartn_y", "Cartn_z")
    columns = [cif[f"_atom_site.{field}"] for field in fields]
    models = cif.get("_atom_site.pdbx_PDB_model_num", ["1"] * len(columns[0]))
    for chain, atom, seq, residue, x, y, z, model in zip(*columns, models):
        if model != models[0] or seq in (".", "?") or atom not in ("N", "CA", "C", "O"):
            continue
        seq_id = int(seq)
        ch = chains.setdefault(chain, {"atoms": {}, "res": {}})
        ch["atoms"].setdefault(atom, []).append((float(x), float(y), float(z), seq_id))
        ch["res"].setdefault(seq_id, residue)
    return chains, meta


def chain_to_l1(atoms, residues=None):
    """Backbone N/CA/C/O arrays aligned to consecutive label_seq; aatype from residue name if present."""
    seq_ids = sorted({seq for _, _, _, seq in atoms.get("CA", [])})
    idx_by_seq = {seq: i for i, seq in enumerate(seq_ids)}
    n_res = len(seq_ids)
    coords = np.zeros((n_res, 4, 3), dtype=np.float16)
    mask = np.zeros((n_res, 4), dtype=np.float16)
    for a_i, name in enumerate(("N", "CA", "C", "O")):
        for x, y, z, seq in atoms.get(name, []):
            i = idx_by_seq.get(seq)
            if i is not None and mask[i, a_i] == 0:
                coords[i, a_i] = (x, y, z); mask[i, a_i] = 1
    aatype = np.full(n_res, C.RESIDX["X"], dtype=np.int8)
    for seq, i in sorted(idx_by_seq.items(), key=lambda kv: kv[1]):
        one = THREE_TO_ONE.get((residues or {}).get(seq, "UNK"))
        if one:
            aatype[i] = C.RESIDX[one]
    return coords, mask, aatype, n_res


def passes_filters(meta, seq_len, aa_counts):
    method = meta.get("method", "")
    if "NMR" in method.upper():
        return False, "nmr"
    try:
        if float(meta.get("resolution", 99)) >= 9.0:
            return False, "resolution"
    except ValueError:
        pass
    if not (16 <= seq_len <= 1024):
        return False, "len"
    if aa_counts and max(aa_counts.values()) / sum(aa_counts.values()) > 0.30:
        return False, "single_aa"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--date-cutoff", type=date.fromisoformat,
                    help="latest initial PDB release date (default: data.pdb.train_date_cutoff)")
    ap.add_argument("--out-manifest", default="data_cache/l1/manifest.jsonl")
    a = ap.parse_args()
    out = Path(a.out_manifest); out.parent.mkdir(parents=True, exist_ok=True)
    data_cfg = yaml.safe_load(Path(a.config).read_text())["data"]
    cutoff = a.date_cutoff or date.fromisoformat(
        str(data_cfg.get("pdb", {}).get("train_date_cutoff", "2020-12-31"))
    )
    cif_dir = Path(data_cfg["base_dir"]) / "pdb"
    rows_out = []
    for cif in sorted(cif_dir.glob("*.cif*")):
        try:
            chains, meta = parse_mmcif_atoms(cif)
        except (KeyError, OSError, ValueError) as exc:
            print(f"[skip] {cif.name}: {exc}")
            continue
        release_date = meta["release_date"]
        if release_date is None or release_date > cutoff:
            print(f"[skip] {cif.name}: release date {release_date or 'unknown'} (cutoff {cutoff})")
            continue
        for ch, atoms in chains.items():
            coords, mask, aatype, n_res = chain_to_l1(atoms.get("atoms", {}), atoms.get("res"))
            one = [C.RESTYPES[int(x)] for x in aatype]
            aa_counts = {k: one.count(k) for k in set(one)}
            ok, _ = passes_filters(meta, n_res, aa_counts)
            if not ok:
                continue
            npz = cif.with_name(f"{cif.stem}_{ch}.npz")
            np.savez_compressed(npz, coords_bb=coords, mask_bb=mask, aatype=aatype, n_res=n_res)
            rows_out.append({"sample_id": f"{cif.stem}_{ch}", "struct_path": str(npz),
                             "msa_path": None, "is_truth": True})
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows_out)
    print(f"kept {len(rows_out)} chains")


if __name__ == "__main__":
    main()
